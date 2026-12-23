"""HTTP API: the streaming chat endpoint plus read-only views for the UI."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, StringConstraints
from sqlalchemy import delete, func, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from laboral import retrieval
from laboral.agent import AgentEvent, AgentRun, run_agent
from laboral.api import metrics
from laboral.api.ratelimit import RateLimiter
from laboral.config import DATA_DIR, Settings, get_settings, local_today
from laboral.db import get_sessionmaker, session_scope
from laboral.embeddings import Embedder, build_embedder
from laboral.llm import build_provider
from laboral.llm.base import LLMProvider, Message
from laboral.llm.offline import OfflineProvider
from laboral.models import Chunk, Conversation, Trace
from laboral.tools.registry import TOOLS, ToolContext

log = logging.getLogger("laboral.api")
EVAL_REPORTS = {
    "retrieval": DATA_DIR / "eval" / "retrieval.json",
    "agent": DATA_DIR / "eval" / "agent.json",
}


class ChatRequest(BaseModel):
    # Stripped before the length checks, so "   " is rejected; the configurable
    # max_question_chars applies on top of this hard ceiling.
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=2, max_length=4000)
    ]
    conversation_id: uuid.UUID | None = None


SessionDep = Annotated[AsyncSession, Depends(session_scope)]


def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def client_key(request: Request, settings: Settings) -> str:
    if settings.forwarded_hops:
        hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",")]
        hops = [h for h in hops if h]
        if len(hops) >= settings.forwarded_hops:
            return hops[-settings.forwarded_hops]
    return request.client.host if request.client else "unknown"


async def tokens_used_today(session: AsyncSession) -> int:
    """Tokens of today's answers (UTC day), cancelled and failed ones included."""
    midnight = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    used = await session.scalar(
        select(func.coalesce(func.sum(Trace.input_tokens + Trace.output_tokens), 0)).where(
            Trace.created_at >= midnight
        )
    )
    return int(used or 0)


def create_app(
    settings: Settings | None = None,
    *,
    provider: LLMProvider | None = None,
    embedder: Embedder | None = None,
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.embedder = embedder or build_embedder(settings)
        app.state.provider = provider or build_provider(settings)
        app.state.limiter = RateLimiter(settings.rate_limit_per_minute, settings.rate_limit_per_day)
        app.state.read_limiter = RateLimiter(
            settings.read_limit_per_minute, settings.read_limit_per_day
        )
        app.state.answer_slots = asyncio.Semaphore(settings.max_concurrent_answers)
        app.state.reserved_tokens = 0
        app.state.index_problem = await check_index(app.state.embedder.name)
        if app.state.index_problem:
            log.error("search index problem: %s", app.state.index_problem)
        cleaner = asyncio.create_task(retention_loop(settings.retention_days))
        log.info("ready: provider=%s model=%s", app.state.provider.name, app.state.provider.model)
        yield
        cleaner.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await cleaner

    app = FastAPI(
        title="Laboral CO",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/api/docs" if settings.environment != "production" else None,
        openapi_url="/api/openapi.json" if settings.environment != "production" else None,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def security_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers.setdefault(
            "Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'"
        )
        return response

    def read_limit(request: Request) -> None:
        wait = request.app.state.read_limiter.check(client_key(request, settings))
        if wait is not None:
            metrics.RATE_LIMITED.inc()
            raise HTTPException(429, "too many requests", {"Retry-After": str(int(wait) + 1)})

    def is_admin(authorization: str) -> bool:
        token = settings.admin_token.get_secret_value() if settings.admin_token else ""
        if len(token) < 16:  # unset or too short to be a secret: nobody is admin
            return False
        expected = f"Bearer {token}"
        return hmac.compare_digest(authorization.encode(), expected.encode())

    ReadLimited = Depends(read_limit)

    @app.get("/healthz")
    async def healthz(session: SessionDep) -> dict[str, str]:
        await session.execute(text("SELECT 1"))
        return {"status": "ok"}

    @app.get("/readyz", response_model=None)
    async def readyz(request: Request, session: SessionDep) -> dict[str, Any] | JSONResponse:
        """Ready to answer: the corpus is loaded and was embedded with the running model."""
        corpus = await retrieval.corpus_stats(session)
        problem = request.app.state.index_problem or (None if corpus else "the corpus is empty")
        body = {"status": "ready" if problem is None else "not ready", "corpus": corpus}
        if problem:
            return JSONResponse({**body, "problem": problem}, status_code=503)
        return body

    @app.get("/metrics")
    async def prometheus() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/api/meta")
    async def meta(request: Request, session: SessionDep) -> dict[str, Any]:
        used = await tokens_used_today(session)
        current: LLMProvider = request.app.state.provider
        return {
            "provider": current.name,
            "model": current.model,
            "embedding_model": request.app.state.embedder.name,
            "corpus": await retrieval.corpus_stats(session),
            "tools": [{"name": t.name, "description": t.description} for t in TOOLS.values()],
            "limits": {
                "max_question_chars": settings.max_question_chars,
                "max_turns_per_conversation": settings.max_turns_per_conversation,
                "per_minute": settings.rate_limit_per_minute,
                "per_day": settings.rate_limit_per_day,
                "retention_days": settings.retention_days,
            },
            "budget": {
                "daily_tokens": settings.daily_token_budget,
                "used_today": used,
                # The next answer would not fit: it goes to the no-model mode.
                "exhausted": used + settings.budget_reservation_tokens
                > settings.daily_token_budget,
            },
        }

    @app.get("/api/search", dependencies=[ReadLimited])
    async def search(
        request: Request,
        session: SessionDep,
        q: Annotated[str, Query(min_length=2, max_length=300)],
        strategy: retrieval.Strategy = retrieval.DEFAULT_STRATEGY,
        k: Annotated[int, Query(ge=1, le=20)] = 6,
        include_repealed: bool = False,
    ) -> dict[str, Any]:
        hits = await retrieval.search(
            session,
            request.app.state.embedder,
            q,
            top_k=k,
            strategy=strategy,
            include_repealed=include_repealed,
            rrf_k=settings.rrf_k,
        )
        return {"results": [hit.__dict__ for hit in hits]}

    @app.get("/api/articles/{label}", dependencies=[ReadLimited])
    async def article(label: str, session: SessionDep) -> dict[str, Any]:
        found = await retrieval.get_article(session, label.upper())
        if found is None:
            raise HTTPException(404, "article not found")
        return {
            "id": found.label,
            "number": found.number,
            "title": found.title,
            "path": found.path,
            "status": found.status,
            "notes": found.notes,
            "text": found.text,
            "url": found.url,
        }

    @app.get("/api/traces", dependencies=[ReadLimited])
    async def traces(
        session: SessionDep,
        ids: Annotated[str | None, Query(max_length=50 * 37)] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 25,
        authorization: Annotated[str, Header()] = "",
    ) -> dict[str, Any]:
        """The visitor's own traces (ids kept by their browser), or every trace for the admin."""
        query = select(Trace).order_by(Trace.created_at.desc())
        if ids:
            try:
                wanted = [uuid.UUID(i) for i in ids.split(",") if i][:50]
            except ValueError as exc:
                raise HTTPException(422, "ids must be comma-separated UUIDs") from exc
            query = query.where(Trace.id.in_(wanted))
        elif is_admin(authorization):
            query = query.limit(limit)
        else:
            raise HTTPException(401, "send the ids of your traces, or the admin token")
        rows = await session.scalars(query)
        return {"traces": [trace_summary(t) for t in rows]}

    @app.get("/api/traces/{trace_id}", dependencies=[ReadLimited])
    async def trace(trace_id: uuid.UUID, session: SessionDep) -> dict[str, Any]:
        # The random id is the capability: only the browser that asked knows it.
        found = await session.get(Trace, trace_id)
        if found is None:
            raise HTTPException(404, "trace not found")
        return {**trace_summary(found), "answer": found.answer, "steps": found.steps}

    @app.get("/api/eval")
    async def eval_report() -> dict[str, Any]:
        return {
            kind: await asyncio.to_thread(read_json, path) for kind, path in EVAL_REPORTS.items()
        }

    @app.post("/api/chat")
    async def chat(body: ChatRequest, request: Request) -> StreamingResponse:
        question = body.question
        if len(question) > settings.max_question_chars:
            raise HTTPException(413, f"question longer than {settings.max_question_chars} chars")
        wait = request.app.state.limiter.check(client_key(request, settings))
        if wait is not None:
            metrics.RATE_LIMITED.inc()
            raise HTTPException(
                429, "too many questions; try again later", {"Retry-After": str(int(wait) + 1)}
            )
        paid = request.app.state.provider.name != "offline"
        if paid and request.app.state.answer_slots.locked():
            raise HTTPException(
                503, "the assistant is busy; try again in a few seconds", {"Retry-After": "5"}
            )

        async with get_sessionmaker()() as session:
            if body.conversation_id is not None:
                conversation = await session.get(Conversation, body.conversation_id)
                if conversation is None:
                    raise HTTPException(404, "conversation not found")
                if conversation.turns >= settings.max_turns_per_conversation:
                    raise HTTPException(409, "conversation is full; start a new one")

        return StreamingResponse(
            stream_answer(request, question, body.conversation_id, settings),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


def read_json(path: Path) -> Any:
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def trace_summary(trace: Trace) -> dict[str, Any]:
    return {
        "id": str(trace.id),
        "created_at": trace.created_at.isoformat() if trace.created_at else None,
        "question": trace.question,
        "provider": trace.provider,
        "model": trace.model,
        "status": trace.status,
        "citations": trace.citations,
        "tools": [s["name"] for s in trace.steps if s.get("type") == "tool"],
        "input_tokens": trace.input_tokens,
        "output_tokens": trace.output_tokens,
        "cost_usd": float(trace.cost_usd or 0),
        "latency_ms": trace.latency_ms,
    }


async def check_index(embedder_name: str) -> str | None:
    """Say why search would be wrong: chunks embedded with another model than the running one."""
    try:
        async with get_sessionmaker()() as session:
            models = set(await session.scalars(select(Chunk.embedding_model).distinct()))
    except DBAPIError as exc:  # pragma: no cover - the database is checked by /healthz too
        return f"cannot read the index: {exc.__class__.__name__}"
    others = models - {embedder_name}
    if others:
        return (
            f"chunks were embedded with {sorted(others)} but the API embeds questions with "
            f"{embedder_name}; run `laboral ingest` again"
        )
    return None


async def delete_expired(retention_days: int) -> int:
    cutoff = datetime.now(UTC) - timedelta(days=retention_days)
    async with get_sessionmaker()() as session:
        traces = await session.execute(delete(Trace).where(Trace.created_at < cutoff))
        await session.execute(delete(Conversation).where(Conversation.created_at < cutoff))
        await session.commit()
    return int(getattr(traces, "rowcount", 0) or 0)


async def retention_loop(retention_days: int, every_seconds: float = 6 * 3600) -> None:
    """Delete questions and answers older than the retention period, now and every 6 hours."""
    while True:
        try:
            removed = await delete_expired(retention_days)
            if removed:
                log.info("retention: deleted %d traces older than %d days", removed, retention_days)
        except Exception:
            log.exception("retention cleanup failed")
        await asyncio.sleep(every_seconds)


async def save_trace(trace: Trace) -> None:
    async with get_sessionmaker()() as session:
        session.add(trace)
        await session.commit()


async def stream_answer(
    request: Request, question: str, conversation_id: uuid.UUID | None, settings: Settings
) -> AsyncIterator[str]:
    """Run one answer and stream its events.

    The trace is written even when the client disconnects or something fails, so every
    token the model spent counts against the daily budget.
    """
    state = request.app.state
    provider: LLMProvider = state.provider
    run = AgentRun()
    trace_id = uuid.uuid4()
    started = datetime.now(UTC)
    budget_hit = finished = saved = False
    holds_slot = False
    reserved = 0
    stored_conversation = conversation_id  # a new conversation exists only once committed

    def make_trace(status: str) -> Trace:
        return Trace(
            id=trace_id,
            conversation_id=stored_conversation,
            question=question,
            answer=run.answer,
            provider=provider.name,
            model=provider.model,
            status=status,
            steps=run.steps,
            citations=run.citations,
            input_tokens=run.usage.input_tokens,
            output_tokens=run.usage.output_tokens,
            cost_usd=run.cost,
            latency_ms=run.latency_ms
            or round((datetime.now(UTC) - started).total_seconds() * 1000),
        )

    try:
        async with get_sessionmaker()() as session:
            if provider.name != "offline":
                await state.answer_slots.acquire()
                holds_slot = True
                used = await tokens_used_today(session)
                pending = state.reserved_tokens + settings.budget_reservation_tokens
                if used + pending > settings.daily_token_budget:
                    provider, budget_hit = OfflineProvider(), True
                else:
                    reserved = settings.budget_reservation_tokens
                    state.reserved_tokens += reserved

            if conversation_id is None:
                conversation = Conversation(id=uuid.uuid4(), transcript=[], turns=0)
                session.add(conversation)
                await session.flush()
            else:
                try:
                    # Locks the row until this answer is stored, so two answers to the same
                    # conversation cannot overwrite each other's transcript.
                    found = await session.get(
                        Conversation,
                        conversation_id,
                        with_for_update={"nowait": True},
                        populate_existing=True,
                    )
                except DBAPIError:
                    run.status = "busy"
                    yield sse(
                        "error", {"message": "Ya hay una respuesta en curso en esta conversación."}
                    )
                    yield sse("done", {"status": "busy", "trace_id": None})
                    finished = saved = True  # nothing ran, nothing to store
                    return
                if found is None or found.turns >= settings.max_turns_per_conversation:
                    yield sse("error", {"message": "La conversación ya no admite más preguntas."})
                    yield sse("done", {"status": "full", "trace_id": None})
                    finished = saved = True
                    return
                conversation = found
            # Another model's turns cannot be replayed into the offline mode; start clean.
            history = [] if budget_hit else [Message.from_json(m) for m in conversation.transcript]

            yield sse(
                "meta",
                {
                    "conversation_id": str(conversation.id),
                    "trace_id": str(trace_id),
                    "provider": provider.name,
                    "model": provider.model,
                    "budget_exhausted": budget_hit,
                },
            )
            ctx = ToolContext(session, state.embedder, settings.retrieval_top_k)
            with metrics.LATENCY.time():
                event: AgentEvent
                async for event in run_agent(
                    provider,
                    ctx,
                    history,
                    question,
                    run,
                    max_steps=settings.max_agent_steps,
                    today=local_today(settings),
                ):
                    if event.type == "tool_result":
                        metrics.TOOL_CALLS.labels(
                            event.data["name"], str(event.data["is_error"])
                        ).inc()
                    if event.type == "done":
                        event.data["trace_id"] = str(trace_id)
                        finished = True
                    yield sse(event.type, event.data)

            status = "budget" if budget_hit and run.status == "ok" else run.status
            if run.status == "ok" and not budget_hit:
                conversation.transcript = [
                    *conversation.transcript,
                    *(m.to_json() for m in run.messages),
                ]
                conversation.turns += 1
            stored_conversation = conversation.id
            session.add(make_trace(status))
            await session.commit()
            saved = True
            record_metrics(status, provider.name, run)
    except Exception:
        log.exception("answer %s failed", trace_id)
        run.status = "error"
        if not finished:
            yield sse("error", {"message": "Error interno. Intenta de nuevo."})
            yield sse("done", {"status": "error", "trace_id": str(trace_id)})
            finished = True
    finally:
        if reserved:
            state.reserved_tokens -= reserved
        if holds_slot:
            state.answer_slots.release()
        if not saved:
            # The client left mid-answer ("cancelled") or something broke: store what was
            # spent. Shielded so the save survives the cancellation that brought us here.
            status = "error" if finished else "cancelled"
            record_metrics(status, provider.name, run)
            try:
                await asyncio.shield(save_trace(make_trace(status)))
            except Exception:
                log.exception("could not store trace %s", trace_id)


def record_metrics(status: str, provider: str, run: AgentRun) -> None:
    metrics.QUESTIONS.labels(status, provider).inc()
    metrics.TOKENS.labels("input").inc(run.usage.input_tokens)
    metrics.TOKENS.labels("output").inc(run.usage.output_tokens)
