import json

import pytest

from laboral.agent import AgentRun, cited_labels, run_agent, tool_specs
from laboral.llm.base import Message, ProviderError, ToolCall, TurnComplete, Usage
from laboral.llm.offline import OfflineProvider
from laboral.tools.registry import ToolContext
from tests.fakes import ScriptedProvider, ScriptedTurn


@pytest.fixture
def ctx(session, embedder):
    return ToolContext(session, embedder, top_k=4)


async def collect(provider, ctx, question, history=None, max_steps=6):
    run = AgentRun()
    events = [
        e async for e in run_agent(provider, ctx, history or [], question, run, max_steps=max_steps)
    ]
    return run, events


def test_cited_labels():
    text = "Según [CST-64] y [L52_1975-1], también [CST-64] y [CST-161A]. No [cst-1] ni [64]."
    assert cited_labels(text) == ["CST-64", "L52_1975-1", "CST-161A"]


def test_tool_specs_cover_every_tool():
    names = [s.name for s in tool_specs()]
    assert names == [
        "search_law",
        "get_article",
        "calculate_settlement",
        "calculate_severance",
        "count_business_days",
        "wage_parameters",
    ]


async def test_tool_loop_validates_citations(ctx):
    provider = ScriptedProvider(
        [
            ScriptedTurn(
                text="Voy a buscar.",
                tool_calls=[ToolCall("c1", "search_law", {"query": "despido sin justa causa"})],
            ),
            ScriptedTurn(text="Te deben una indemnización [CST-64]. Ver también [CST-999]."),
        ]
    )
    run, events = await collect(provider, ctx, "¿Me pueden despedir sin justa causa?")
    types = [e.type for e in events]
    assert types[0] == "step"
    assert "tool_call" in types and "tool_result" in types
    assert types[-2:] == ["citations", "done"]
    assert run.status == "ok"
    assert run.citations == ["CST-64"]
    assert run.invalid_citations == ["CST-999"]
    citations = next(e for e in events if e.type == "citations").data
    assert citations["sources"][0]["url"].endswith("#64")
    assert run.answer.startswith("Voy a buscar.")
    assert [m.role for m in run.messages] == ["user", "assistant", "tool", "assistant"]
    # the second request replayed the whole loop, tool result included
    assert [m.role for m in provider.requests[1]] == ["user", "assistant", "tool"]
    assert run.usage.input_tokens == 200
    tool_steps = [s for s in run.steps if s["type"] == "tool"]
    assert tool_steps[0]["sources"][0] == "CST-64"


async def test_calculator_legal_basis_counts_as_a_source(ctx):
    provider = ScriptedProvider(
        [
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        "c1",
                        "calculate_severance",
                        {
                            "monthly_salary": 2500000,
                            "start_date": "2023-09-01",
                            "end_date": "2025-11-30",
                        },
                    )
                ]
            ),
            ScriptedTurn(text="Son 4.583.333 pesos [CST-64]."),
        ]
    )
    run, _ = await collect(provider, ctx, "¿Cuánto me deben?")
    assert run.citations == ["CST-64"]


async def test_tool_errors_go_back_to_the_model(ctx):
    provider = ScriptedProvider(
        [
            ScriptedTurn(tool_calls=[ToolCall("c1", "wage_parameters", {"year": 1800})]),
            ScriptedTurn(text="No tengo ese año."),
        ]
    )
    run, events = await collect(provider, ctx, "salario mínimo de 1800")
    result = next(e for e in events if e.type == "tool_result")
    assert result.data["is_error"]
    assert "inválidos" in result.data["data"]["error"]
    assert provider.requests[1][-1].tool_results[0].is_error
    assert run.status == "ok"


async def test_step_limit(ctx):
    looping = [
        ScriptedTurn(tool_calls=[ToolCall(f"c{i}", "wage_parameters", {"year": 2025})])
        for i in range(3)
    ]
    provider = ScriptedProvider(looping)
    run, events = await collect(provider, ctx, "loop", max_steps=2)
    assert run.status == "error"
    assert any(e.type == "error" and "límite" in e.data["message"] for e in events)
    # The model is told before its last turn, and that turn's tool calls never run.
    assert "último paso" not in provider.systems[0] and "último paso" in provider.systems[1]
    assert sum(e.type == "tool_result" for e in events) == 1


async def test_unexpected_provider_exception_is_contained(ctx):
    provider = ScriptedProvider([ScriptedTurn(error=KeyError("parts"))])
    run, events = await collect(provider, ctx, "hola")
    assert run.status == "error"
    assert events[-1].type == "done"


async def test_refusal_and_truncation(ctx):
    run, _events = await collect(
        ScriptedProvider([ScriptedTurn(stop_reason="refusal")]), ctx, "algo prohibido"
    )
    assert run.status == "refused"
    truncated = ScriptedTurn(
        tool_calls=[ToolCall("c1", "search_law", {"query": "x"})], stop_reason="max_tokens"
    )
    run, _ = await collect(ScriptedProvider([truncated]), ctx, "algo largo")
    assert run.status == "truncated"
    # A text answer cut by the token limit is not reported as a complete one either.
    cut = ScriptedTurn(text="La respuesta empieza y", stop_reason="max_tokens")
    run, events = await collect(ScriptedProvider([cut]), ctx, "algo largo")
    assert run.status == "truncated"
    assert any(e.type == "error" and "truncada" in e.data["message"] for e in events)


async def test_provider_error_is_reported(ctx):
    class Broken:
        name, model = "broken", "x"

        async def stream(self, system, messages, tools):
            raise ProviderError("quota reached")
            yield  # pragma: no cover

    run, events = await collect(Broken(), ctx, "hola")
    assert run.status == "error"
    assert events[1].data == {"message": "quota reached"}
    assert events[-1].type == "done"


async def test_history_is_prepended(ctx):
    provider = ScriptedProvider([ScriptedTurn(text="Claro.")])
    history = [Message(role="user", text="antes"), Message(role="assistant", text="ok")]
    await collect(provider, ctx, "después", history=history)
    assert [m.text for m in provider.requests[0]] == ["antes", "ok", "después"]


async def test_offline_provider_answers_with_articles(ctx):
    run, _events = await collect(
        OfflineProvider(), ctx, "¿cuántos días de vacaciones me corresponden?"
    )
    assert run.status == "ok"
    assert run.citations
    assert "modo sin modelo" in run.answer
    run, _ = await collect(OfflineProvider(), ctx, "¿qué dice el artículo 249?")
    assert run.citations == ["CST-249"]
    tool_calls = [s["name"] for s in run.steps if s["type"] == "tool"]
    assert tool_calls == ["get_article"]


async def test_offline_provider_without_matches():
    provider = OfflineProvider()
    messages = [
        Message(role="user", text="hola"),
        Message(role="assistant", tool_calls=[ToolCall("x", "search_law", {"query": "hola"})]),
        Message(role="tool", tool_results=[]),
    ]
    from laboral.llm.base import ToolResult

    messages[2].tool_results.append(ToolResult("x", "search_law", json.dumps({"results": []})))
    events = [e async for e in provider.stream("", messages, [])]
    final = events[-1]
    assert isinstance(final, TurnComplete)
    assert "No encontré" in final.message.text


def test_message_json_roundtrip():
    message = Message(
        role="assistant",
        text="hola",
        tool_calls=[ToolCall("1", "search_law", {"query": "q"})],
        provider="anthropic",
        raw=[{"type": "text", "text": "hola"}],
    )
    assert Message.from_json(json.loads(json.dumps(message.to_json()))) == message
    assert Usage().input_tokens == 0
