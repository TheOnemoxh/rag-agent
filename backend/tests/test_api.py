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
from laboral.llm.offline import ScriptedProvider, ScriptedTurn
from laboral.models import Trace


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

    traces = (await client.get("/api/traces")).json()["traces"]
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
    client = await make_client(provider=scripted(), daily_token_budget=500)
    await client.post("/api/chat", json={"question": "primera"})  # spends 1200 tokens
    events = parse_sse((await client.post("/api/chat", json={"question": "vacaciones"})).text)
    meta = events[0][1]
    assert meta["budget_exhausted"] is True and meta["provider"] == "offline"
    assert (await client.get("/api/meta")).json()["budget"]["exhausted"] is True
    traces = (await client.get("/api/traces")).json()["traces"]
    assert traces[0]["status"] == "budget"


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
