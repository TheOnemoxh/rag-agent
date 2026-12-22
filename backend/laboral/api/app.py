"""HTTP API: the streaming chat endpoint plus read-only views for the UI."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from laboral import retrieval
from laboral.agent import AgentEvent, AgentRun, run_agent
from laboral.api import metrics
from laboral.api.ratelimit import RateLimiter
from laboral.config import DATA_DIR, Settings, get_settings
from laboral.db import get_sessionmaker, session_scope
from laboral.embeddings import Embedder, build_embedder
from laboral.llm import build_provider
from laboral.llm.base import LLMProvider, Message
from laboral.llm.offline import OfflineProvider
from laboral.models import Conversation, Trace
from laboral.tools.registry import TOOLS, ToolContext

log = logging.getLogger("laboral.api")
EVAL_REPORTS = {
    "retrieval": DATA_DIR / "eval" / "retrieval.json",
    "agent": DATA_DIR / "eval" / "agent.json",
}


class ChatRequest(BaseModel):
    question: str = Field(min_length=2)
    conversation_id: uuid.UUID | None = None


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
        log.info("ready: provider=%s model=%s", app.state.provider.name, app.state.provider.model)
        yield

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

    @app.get("/healthz")
    async def healthz(session: AsyncSession = Depends(session_scope)) -> dict[str, str]:
        await session.execute(text("SELECT 1"))
        return {"status": "ok"}

    @app.get("/metrics")
    async def prometheus() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/api/meta")
    async def meta(
        request: Request, session: AsyncSession = Depends(session_scope)
    ) -> dict[str, Any]:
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
            },
            "budget": {
                "daily_tokens": settings.daily_token_budget,
                "used_today": used,
                "exhausted": used >= settings.daily_token_budget,
            },
        }

    @app.get("/api/search")
    async def search(
        request: Request,
        q: str = Query(min_length=2, max_length=300),
        strategy: retrieval.Strategy = retrieval.DEFAULT_STRATEGY,
        k: int = Query(default=6, ge=1, le=20),
        include_repealed: bool = False,
        session: AsyncSession = Depends(session_scope),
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

    @app.get("/api/articles/{label}")
    async def article(label: str, session: AsyncSession = Depends(session_scope)) -> dict[str, Any]:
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

    @app.get("/api/traces")
    async def traces(
        limit: int = Query(default=25, ge=1, le=100),
        session: AsyncSession = Depends(session_scope),
    ) -> dict[str, Any]:
        rows = await session.scalars(select(Trace).order_by(Trace.created_at.desc()).limit(limit))
        return {"traces": [trace_summary(t) for t in rows]}

    @app.get("/api/traces/{trace_id}")
    async def trace(
        trace_id: uuid.UUID, session: AsyncSession = Depends(session_scope)
    ) -> dict[str, Any]:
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
        question = body.question.strip()
        if len(question) > settings.max_question_chars:
            raise HTTPException(413, f"question longer than {settings.max_question_chars} chars")
        wait = request.app.state.limiter.check(client_key(request, settings))
        if wait is not None:
            metrics.RATE_LIMITED.inc()
            raise HTTPException(
                429, "too many questions; try again later", {"Retry-After": str(int(wait) + 1)}
            )

        async with get_sessionmaker()() as session:
            conversation = None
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


async def stream_answer(
    request: Request, question: str, conversation_id: uuid.UUID | None, settings: Settings
) -> AsyncIterator[str]:
    state = request.app.state
    async with get_sessionmaker()() as session:
        if conversation_id is None:
            conversation = Conversation(id=uuid.uuid4(), transcript=[], turns=0)
            session.add(conversation)
            await session.flush()
        else:
            found = await session.get(Conversation, conversation_id)
            assert found is not None  # checked before streaming started
            conversation = found
        history = [Message.from_json(m) for m in conversation.transcript]

        provider: LLMProvider = state.provider
        budget_hit = False
        if (
            provider.name != "offline"
            and await tokens_used_today(session) >= settings.daily_token_budget
        ):
            provider, budget_hit = OfflineProvider(), True
            # Another model's turns cannot be replayed into the offline mode; start clean.
            history = []

        trace_id = uuid.uuid4()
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
        run = AgentRun()
        with metrics.LATENCY.time():
            event: AgentEvent
            async for event in run_agent(
                provider, ctx, history, question, run, max_steps=settings.max_agent_steps
            ):
                if event.type == "tool_result":
                    metrics.TOOL_CALLS.labels(event.data["name"], str(event.data["is_error"])).inc()
                if event.type == "done":
                    event.data["trace_id"] = str(trace_id)
                yield sse(event.type, event.data)

        status = "budget" if budget_hit and run.status == "ok" else run.status
        metrics.QUESTIONS.labels(status, provider.name).inc()
        metrics.TOKENS.labels("input").inc(run.usage.input_tokens)
        metrics.TOKENS.labels("output").inc(run.usage.output_tokens)
        if run.status == "ok" and not budget_hit:
            conversation.transcript = [
                *conversation.transcript,
                *(m.to_json() for m in run.messages),
            ]
            conversation.turns += 1
        session.add(
            Trace(
                id=trace_id,
                conversation_id=conversation.id,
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
                latency_ms=run.latency_ms,
            )
        )
        await session.commit()
