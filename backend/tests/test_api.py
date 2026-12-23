import json

import httpx
import pytest
from asgi_lifespan import LifespanManager
from sqlalchemy import delete

from laboral.api.app import create_app
from laboral.api.ratelimit import RateLimiter
from laboral.config import Settings
from laboral.db import get_sessionmaker
from laboral.llm.base import ToolCall, Usage
from laboral.models import Trace
from tests.fakes import ScriptedProvider, ScriptedTurn


def settings(**overrides):
    values = {
        "environment": "test",
        "database_url": Settings().database_url,
        "embedding_provider": "hashing",
        "rate_limit_per_minute": 100,
        "rate_limit_per_day": 1000,
    }
    return Settings(**{**values, **overrides})


def parse_sse(body: str):
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


@pytest.fixture
async def make_client(database, embedder):
    managers = []

    async def factory(provider=None, **overrides):
        app = create_app(settings(**overrides), provider=provider, embedder=embedder)
        manager = LifespanManager(app)
        await manager.__aenter__()
        managers.append(manager)
        transport = httpx.ASGITransport(app=manager.app)
        client = httpx.AsyncClient(transport=transport, base_url="http://test")
        client.app = app
        return client

    yield factory
    for manager in managers:
        await manager.__aexit__(None, None, None)


@pytest.fixture(autouse=True)
async def clean_traces(database):
    async with get_sessionmaker()() as session:
        await session.execute(delete(Trace))
        await session.commit()


def scripted():
    return ScriptedProvider(
        [
            ScriptedTurn(
                tool_calls=[ToolCall("c1", "search_law", {"query": "despido sin justa causa"})]
            ),
            ScriptedTurn(text="Te deben indemnización [CST-64].", usage=Usage(1000, 200)),
        ]
    )


async def test_health_meta_metrics_and_headers(make_client):
    client = await make_client()
    health = await client.get("/healthz")
    assert health.json() == {"status": "ok"}
    assert health.headers["x-frame-options"] == "DENY"
    meta = (await client.get("/api/meta")).json()
    assert meta["provider"] == "offline"
    assert meta["corpus"] == {"CST": 11, "L52_1975": 2}
    assert len(meta["tools"]) == 6
    assert meta["budget"]["exhausted"] is False
    assert (await client.get("/metrics")).status_code == 200


async def test_search_and_article(make_client):
    client = await make_client()
    results = (await client.get("/api/search", params={"q": "artículo 64"})).json()["results"]
    assert results[0]["label"] == "CST-64"
    fulltext = await client.get(
        "/api/search", params={"q": "cesantías", "strategy": "fulltext", "k": 2}
    )
    assert len(fulltext.json()["results"]) <= 2
    article = (await client.get("/api/articles/cst-23")).json()
    assert article["id"] == "CST-23" and article["notes"]
    assert (await client.get("/api/articles/CST-9999")).status_code == 404
    assert (await client.get("/api/search", params={"q": "x"})).status_code == 422


async def test_chat_streams_and_records_a_trace(make_client):
    client = await make_client(provider=scripted())
    response = await client.post("/api/chat", json={"question": "¿Me pueden despedir así?"})
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert names[-2:] == ["citations", "done"]
    assert "tool_call" in names and "token" in names
    citations = dict(events)["citations"]
    assert citations["sources"][0]["id"] == "CST-64"
    done = dict(events)["done"]
    assert done["status"] == "ok" and done["input_tokens"] == 1100

    traces = (await client.get(f"/api/traces?ids={done['trace_id']}")).json()["traces"]
    assert len(traces) == 1
    assert traces[0]["citations"] == ["CST-64"]
    assert traces[0]["tools"] == ["search_law"]
    detail = (await client.get(f"/api/traces/{done['trace_id']}")).json()
    assert detail["answer"].startswith("Te deben")
    assert [s["type"] for s in detail["steps"]] == ["model", "tool", "model"]
    missing = await client.get("/api/traces/00000000-0000-0000-0000-000000000000")
    assert missing.status_code == 404


async def test_conversation_continues_and_has_a_turn_limit(make_client):
    provider = ScriptedProvider([ScriptedTurn(text="uno"), ScriptedTurn(text="dos")])
    client = await make_client(provider=provider, max_turns_per_conversation=2)
    first = parse_sse((await client.post("/api/chat", json={"question": "hola"})).text)
    conversation_id = first[0][1]["conversation_id"]
    await client.post("/api/chat", json={"question": "sigo", "conversation_id": conversation_id})
    assert [m.text for m in provider.requests[1]] == ["hola", "uno", "sigo"]
    full = await client.post(
        "/api/chat", json={"question": "más", "conversation_id": conversation_id}
    )
    assert full.status_code == 409
    unknown = await client.post(
        "/api/chat",
        json={"question": "hola", "conversation_id": "00000000-0000-0000-0000-000000000000"},
    )
    assert unknown.status_code == 404


async def test_chat_input_limits(make_client):
    client = await make_client(max_question_chars=20, rate_limit_per_minute=100)
    assert (await client.post("/api/chat", json={"question": "x" * 21})).status_code == 413
    assert (await client.post("/api/chat", json={"question": ""})).status_code == 422


async def test_rate_limit(make_client):
    client = await make_client()
    client.app.state.limiter = RateLimiter(per_minute=1, per_day=10)
    assert (await client.post("/api/chat", json={"question": "hola"})).status_code == 200
    limited = await client.post("/api/chat", json={"question": "hola"})
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) > 0


async def test_budget_exhaustion_falls_back_to_offline_mode(make_client):
    client = await make_client(
        provider=scripted(), daily_token_budget=1250, budget_reservation_tokens=100
    )
    await client.post("/api/chat", json={"question": "primera"})  # spends 1200 tokens
    events = parse_sse((await client.post("/api/chat", json={"question": "vacaciones"})).text)
    meta = events[0][1]
    assert meta["budget_exhausted"] is True and meta["provider"] == "offline"
    assert (await client.get("/api/meta")).json()["budget"]["exhausted"] is True
    traces = (await client.get(f"/api/traces?ids={meta['trace_id']}")).json()["traces"]
    assert traces[0]["status"] == "budget"


async def test_trace_list_is_private(make_client):
    client = await make_client(admin_token="s3cret-admin-token-1234")
    events = parse_sse((await client.post("/api/chat", json={"question": "vacaciones"})).text)
    trace_id = events[0][1]["trace_id"]
    assert (await client.get("/api/traces")).status_code == 401
    wrong = await client.get("/api/traces", headers={"Authorization": "Bearer nope"})
    assert wrong.status_code == 401
    admin = await client.get(
        "/api/traces", headers={"Authorization": "Bearer s3cret-admin-token-1234"}
    )
    assert [t["id"] for t in admin.json()["traces"]] == [trace_id]
    other = "00000000-0000-0000-0000-000000000000"
    mine = (await client.get(f"/api/traces?ids={other},{trace_id}")).json()["traces"]
    assert [t["id"] for t in mine] == [trace_id]
    assert (await client.get("/api/traces?ids=not-a-uuid")).status_code == 422
    # An empty or short token never makes anyone an admin.
    weak = await make_client(admin_token="")
    assert (await weak.get("/api/traces", headers={"Authorization": "Bearer "})).status_code == 401


async def test_eval_endpoint(make_client, tmp_path, monkeypatch):
    from laboral.api import app as app_module

    report = tmp_path / "retrieval.json"
    report.write_text('{"questions": 3}', "utf-8")
    monkeypatch.setattr(
        app_module, "EVAL_REPORTS", {"retrieval": report, "agent": tmp_path / "none.json"}
    )
    client = await make_client()
    assert (await client.get("/api/eval")).json() == {"retrieval": {"questions": 3}, "agent": None}


async def test_forwarded_for_is_used_only_when_trusted():
    from starlette.requests import Request

    from laboral.api.app import client_key

    scope = {
        "type": "http",
        "headers": [(b"x-forwarded-for", b"6.6.6.6, 203.0.113.9, 10.0.0.1")],
        "client": ("10.0.0.1", 1234),
    }
    request = Request(scope)
    assert client_key(request, settings()) == "10.0.0.1"
    # One proxy: its own entry is the last one; a forged first entry is ignored.
    assert client_key(request, settings(forwarded_hops=1)) == "10.0.0.1"
    assert client_key(request, settings(forwarded_hops=2)) == "203.0.113.9"
    assert client_key(request, settings(forwarded_hops=5)) == "10.0.0.1"
    assert (
        client_key(Request({"type": "http", "headers": [], "client": None}), settings())
        == "unknown"
    )


def test_rate_limiter_windows():
    limiter = RateLimiter(per_minute=2, per_day=3)
    assert limiter.check("a", now=0) is None
    assert limiter.check("a", now=1) is None
    assert limiter.check("a", now=2) == pytest.approx(58)
    assert limiter.check("a", now=61) is None
    assert limiter.check("a", now=200) == pytest.approx(86_400 - 200)
    assert limiter.check("a", now=86_401) is None  # the first hit expired
    limiter.reset()
    assert limiter.check("a", now=0) is None


async def test_cancelled_answer_still_counts_its_tokens(make_client):
    from types import SimpleNamespace

    from laboral.api.app import stream_answer

    client = await make_client(provider=scripted())
    request = SimpleNamespace(app=client.app)
    answer = stream_answer(request, "despido", None, settings())
    seen = []
    async for chunk in answer:
        seen.append(chunk)
        if chunk.startswith("event: tool_result"):
            break
    await answer.aclose()  # what Starlette does when the browser goes away
    trace_id = parse_sse(seen[0])[0][1]["trace_id"]
    trace = (await client.get(f"/api/traces/{trace_id}")).json()
    assert trace["status"] == "cancelled"
    assert trace["input_tokens"] == 100 and trace["output_tokens"] == 20
    assert client.app.state.reserved_tokens == 0
    assert not client.app.state.answer_slots.locked()


async def test_second_answer_to_a_busy_conversation_is_refused(make_client):
    from sqlalchemy import select

    from laboral.models import Conversation

    provider = ScriptedProvider([ScriptedTurn(text="uno"), ScriptedTurn(text="dos")])
    client = await make_client(provider=provider)
    first = parse_sse((await client.post("/api/chat", json={"question": "hola"})).text)
    conversation_id = first[0][1]["conversation_id"]
    async with get_sessionmaker()() as session:
        await session.execute(
            select(Conversation).where(Conversation.id == conversation_id).with_for_update()
        )
        busy = await client.post(
            "/api/chat", json={"question": "otra", "conversation_id": conversation_id}
        )
        await session.rollback()
    events = parse_sse(busy.text)
    assert events[-1] == ("done", {"status": "busy", "trace_id": None})


async def test_paid_answers_are_capped_and_reads_are_rate_limited(make_client):
    client = await make_client(provider=scripted(), max_concurrent_answers=1)
    await client.app.state.answer_slots.acquire()
    busy = await client.post("/api/chat", json={"question": "hola"})
    assert busy.status_code == 503 and busy.headers["retry-after"] == "5"
    client.app.state.answer_slots.release()

    client.app.state.read_limiter = RateLimiter(per_minute=1, per_day=10)
    assert (await client.get("/api/search?q=vacaciones")).status_code == 200
    assert (await client.get("/api/search?q=vacaciones")).status_code == 429


async def test_question_is_validated(make_client):
    client = await make_client()
    assert (await client.post("/api/chat", json={"question": "   "})).status_code == 422
    long = await client.post("/api/chat", json={"question": "a" * 4001})
    assert long.status_code == 422


async def test_provider_failure_is_reported_and_traced(make_client):
    provider = ScriptedProvider([ScriptedTurn(error=RuntimeError("boom"))])
    client = await make_client(provider=provider)
    events = parse_sse((await client.post("/api/chat", json={"question": "hola"})).text)
    assert ("error", {"message": "Error interno al consultar el modelo."}) in events
    done = events[-1][1]
    trace = (await client.get(f"/api/traces/{done['trace_id']}")).json()
    assert trace["status"] == "error"


async def test_readiness_and_retention(make_client):
    from datetime import UTC, datetime, timedelta

    from laboral.api.app import delete_expired

    client = await make_client()
    ready = await client.get("/readyz")
    assert ready.status_code == 200 and ready.json()["status"] == "ready"
    client.app.state.index_problem = "index built with another model"
    assert (await client.get("/readyz")).status_code == 503

    events = parse_sse((await client.post("/api/chat", json={"question": "hola"})).text)
    trace_id = events[0][1]["trace_id"]
    async with get_sessionmaker()() as session:
        trace = await session.get(Trace, trace_id)
        trace.created_at = datetime.now(UTC) - timedelta(days=31)
        await session.commit()
    assert await delete_expired(30) == 1
    assert (await client.get(f"/api/traces/{trace_id}")).status_code == 404


def test_rate_limiter_forgets_idle_clients():
    limiter = RateLimiter(per_minute=5, per_day=10)
    limiter.check("a", now=0)
    limiter.check("b", now=80_000)
    limiter.check("c", now=90_000)  # an hour after the last purge: purges idle "a"
    assert set(limiter._hits) == {"b", "c"}
