import asyncio
from decimal import Decimal
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from google.genai import errors, types

from laboral.config import Settings
from laboral.llm import build_provider, cost_usd
from laboral.llm.anthropic_provider import AnthropicProvider, to_anthropic_messages
from laboral.llm.base import (
    Message,
    ProviderError,
    TextDelta,
    ToolCall,
    ToolResult,
    ToolSpec,
    TurnComplete,
    Usage,
)
from laboral.llm.gemini_provider import GeminiProvider, to_gemini_contents
from laboral.llm.offline import OfflineProvider

TOOLS = [ToolSpec("search_law", "busca", {"type": "object", "properties": {}})]


def transcript():
    return [
        Message(role="user", text="hola"),
        Message(
            role="assistant",
            text="busco",
            tool_calls=[ToolCall("t1", "search_law", {"query": "q"})],
            provider="other",
        ),
        Message(role="tool", tool_results=[ToolResult("t1", "search_law", '{"results": []}')]),
        Message(role="assistant", provider="other"),
    ]


# ---------------------------------------------------------------- Anthropic


class Block(SimpleNamespace):
    def model_dump(self, mode="json", exclude_none=True):
        return {k: v for k, v in vars(self).items() if v is not None}


class FakeStream:
    def __init__(self, events, final, error=None):
        self.events, self.final, self.error = events, final, error

    async def __aenter__(self):
        if self.error:
            raise self.error
        return self

    async def __aexit__(self, *exc):
        return False

    def __aiter__(self):
        async def gen():
            for event in self.events:
                if isinstance(event, Exception):
                    raise event
                yield event

        return gen()

    async def get_final_message(self):
        return self.final


class FakeAnthropic:
    def __init__(self, streams):
        self.streams = list(streams)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **request):
        self.requests.append(request)
        return self.streams.pop(0)


def final_message(blocks, stop_reason="end_turn"):
    return SimpleNamespace(
        content=blocks,
        stop_reason=stop_reason,
        usage=SimpleNamespace(
            input_tokens=120,
            output_tokens=30,
            cache_read_input_tokens=None,
            cache_creation_input_tokens=None,
        ),
    )


def test_to_anthropic_messages():
    replayed = Message(
        role="assistant",
        provider="anthropic",
        raw=[
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "x"},
        ],
    )
    messages = to_anthropic_messages([*transcript(), replayed])
    assert messages[0] == {"role": "user", "content": "hola"}
    assert messages[1]["content"][1] == {
        "type": "tool_use",
        "id": "t1",
        "name": "search_law",
        "input": {"query": "q"},
    }
    assert messages[2]["content"][0]["type"] == "tool_result"
    assert messages[3]["content"] == [{"type": "text", "text": "…"}]
    assert messages[4]["content"][0]["signature"] == "sig"  # replayed verbatim


async def test_anthropic_streams_text_and_tool_calls():
    blocks = [
        Block(type="thinking", thinking="", signature="s"),
        Block(type="text", text="Busco."),
        Block(type="tool_use", id="tu1", name="search_law", input={"query": "cesantías"}),
    ]
    stream = FakeStream(
        [SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text="Busco.")],
        final_message(blocks, "tool_use"),
    )
    client = FakeAnthropic([stream])
    provider = AnthropicProvider("claude-opus-5-5", client=client)
    events = [e async for e in provider.stream("sys", transcript(), TOOLS)]
    assert events[0] == TextDelta("Busco.")
    final = events[-1]
    assert isinstance(final, TurnComplete)
    assert final.stop_reason == "tool_use"
    assert final.message.tool_calls == [ToolCall("tu1", "search_law", {"query": "cesantías"})]
    assert final.message.raw[0] == {"type": "thinking", "thinking": "", "signature": "s"}
    assert final.usage == Usage(120, 30)
    request = client.requests[0]
    assert request["thinking"] == {"type": "adaptive"}
    assert request["output_config"] == {"effort": "medium"}
    assert request["fallbacks"] == "default"
    assert request["tools"][0]["eager_input_streaming"] is True
    assert request["cache_control"] == {"type": "ephemeral"}


async def test_anthropic_haiku_has_no_fallback_and_maps_stop_reasons():
    for stop, expected in [
        ("refusal", "refusal"),
        ("max_tokens", "max_tokens"),
        ("end_turn", "end_turn"),
    ]:
        client = FakeAnthropic(
            [FakeStream([], final_message([Block(type="text", text="x")], stop))]
        )
        provider = AnthropicProvider("claude-haiku-5-5", client=client)
        events = [e async for e in provider.stream("s", [Message(role="user", text="q")], TOOLS)]
        assert events[-1].stop_reason == expected
        assert "fallbacks" not in client.requests[0]


async def test_anthropic_retries_unparseable_tool_json():
    good = FakeStream([], final_message([Block(type="text", text="ok")]))
    client = FakeAnthropic([FakeStream([ValueError("bad json")], None), good])
    provider = AnthropicProvider("claude-opus-5-5", client=client)
    events = [e async for e in provider.stream("s", [Message(role="user", text="q")], TOOLS)]
    assert events[-1].message.text == "ok"
    assert len(client.requests) == 2

    always_bad = FakeAnthropic([FakeStream([ValueError("bad")], None) for _ in range(3)])
    with pytest.raises(ProviderError, match="unreadable"):
        _ = [e async for e in AnthropicProvider("m", client=always_bad).stream("s", [], TOOLS)]


def _response(code):
    return httpx2.Response(
        code, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    )


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (anthropic.AuthenticationError("no", response=_response(401), body=None), "API key"),
        (anthropic.RateLimitError("slow", response=_response(429), body=None), "rate limit"),
        (anthropic.InternalServerError("boom", response=_response(500), body=None), "500"),
        (anthropic.APIConnectionError(request=httpx2.Request("POST", "https://x")), "reach"),
    ],
)
async def test_anthropic_errors_become_provider_errors(error, message):
    client = FakeAnthropic([FakeStream([], None, error=error)])
    with pytest.raises(ProviderError, match=message):
        _ = [e async for e in AnthropicProvider("m", client=client).stream("s", [], TOOLS)]


def test_anthropic_default_client_is_created_without_network():
    provider = AnthropicProvider("claude-opus-5-5", api_key="test-key")
    assert provider._client is not None


# ---------------------------------------------------------------- Gemini


def chunk(parts, finish=None, usage=None):
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(content=types.Content(role="model", parts=parts), finish_reason=finish)
        ],
        usage_metadata=usage,
    )


class FakeGeminiModels:
    def __init__(self, chunks=None, error=None, errors_by_model=None, stall_models=()):
        self.chunks, self.error, self.calls = chunks or [], error, []
        self.errors_by_model = errors_by_model or {}
        self.stall_models = set(stall_models)

    async def generate_content_stream(self, model, contents, config):
        self.calls.append((model, contents, config))
        if self.error:
            raise self.error
        if model in self.errors_by_model:
            raise self.errors_by_model[model]

        async def gen():
            if model in self.stall_models:
                await asyncio.sleep(10)
            for c in self.chunks:
                yield c

        return gen()


def gemini(models, fallback_models=()):
    return GeminiProvider(
        "gemini-3.5-flash",
        fallback_models=fallback_models,
        client=SimpleNamespace(aio=SimpleNamespace(models=models)),
    )


def test_to_gemini_contents():
    replay = Message(
        role="assistant",
        provider="gemini",
        raw={"role": "model", "parts": [{"text": "hola", "thought_signature": "AAE="}]},
    )
    error_result = Message(
        role="tool", tool_results=[ToolResult("local-1", "search_law", "boom", is_error=True)]
    )
    contents = to_gemini_contents([*transcript(), replay, error_result])
    assert contents[0].role == "user"
    assert contents[1].parts[1].function_call.name == "search_law"
    response = contents[2].parts[0].function_response
    assert response.id == "t1" and response.response == {"result": '{"results": []}'}
    assert contents[3].parts[0].text == "…"
    assert contents[4].parts[0].thought_signature == b"\x00\x01"
    assert contents[5].parts[0].function_response.id is None  # local ids are not sent back
    assert contents[5].parts[0].function_response.response == {"error": "boom"}


async def test_gemini_streams_text_and_function_calls():
    usage = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=50, candidates_token_count=10, thoughts_token_count=5
    )
    models = FakeGeminiModels(
        [
            chunk([types.Part(text="pensando", thought=True), types.Part(text="Busco ")]),
            chunk(
                [
                    types.Part(
                        function_call=types.FunctionCall(name="search_law", args={"query": "q"})
                    )
                ],
                finish=types.FinishReason.STOP,
                usage=usage,
            ),
            types.GenerateContentResponse(candidates=[]),
        ]
    )
    events = [e async for e in gemini(models).stream("sys", transcript(), TOOLS)]
    assert events[0] == TextDelta("Busco ")
    final = events[-1]
    assert final.stop_reason == "tool_use"
    assert final.message.text == "Busco "
    assert final.message.tool_calls[0].id.startswith("local-")
    assert final.usage == Usage(50, 15)
    assert final.message.raw["parts"][2]["function_call"]["name"] == "search_law"
    config = models.calls[0][2]
    assert config.automatic_function_calling.disable is True
    assert config.tools[0].function_declarations[0].name == "search_law"


@pytest.mark.parametrize(
    ("finish", "expected"),
    [
        (types.FinishReason.SAFETY, "refusal"),
        (types.FinishReason.MAX_TOKENS, "max_tokens"),
        (types.FinishReason.MALFORMED_FUNCTION_CALL, "error"),
    ],
)
async def test_gemini_finish_reasons(finish, expected):
    models = FakeGeminiModels([chunk([types.Part(text="x")], finish=finish)])
    events = [e async for e in gemini(models).stream("s", [], TOOLS)]
    assert events[-1].stop_reason == expected


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (errors.ClientError(429, {"error": {"message": "quota"}}), "quota"),
        (errors.ClientError(400, {"error": {"message": "bad"}}), "400"),
        (errors.ServerError(503, {"error": {"message": "down"}}), "unavailable"),
    ],
)
async def test_gemini_errors(error, message):
    with pytest.raises(ProviderError, match=message):
        _ = [e async for e in gemini(FakeGeminiModels(error=error)).stream("s", [], TOOLS)]


@pytest.mark.parametrize(
    "error",
    [
        errors.ServerError(503, {"error": {"message": "overloaded"}}),
        errors.ClientError(429, {"error": {"message": "quota"}}),
    ],
)
async def test_gemini_falls_back_and_keeps_the_model_that_answered(error):
    models = FakeGeminiModels(
        [chunk([types.Part(text="hola")], finish=types.FinishReason.STOP)],
        errors_by_model={"gemini-3.5-flash": error, "backup-1": error},
    )
    provider = gemini(models, fallback_models=["gemini-3.5-flash", "backup-1", "backup-2"])
    events = [e async for e in provider.stream("s", [], TOOLS)]
    assert events[0] == TextDelta("hola")
    assert [c[0] for c in models.calls] == ["gemini-3.5-flash", "backup-1", "backup-2"]
    assert provider.model == "backup-2"
    # The next request starts with the model that worked.
    _ = [e async for e in provider.stream("s", [], TOOLS)]
    assert models.calls[-1][0] == "backup-2"


async def test_gemini_does_not_fall_back_on_a_rejected_request():
    models = FakeGeminiModels(
        errors_by_model={"gemini-3.5-flash": errors.ClientError(400, {"error": {"message": "x"}})}
    )
    provider = gemini(models, fallback_models=["backup-1"])
    with pytest.raises(ProviderError, match="400"):
        _ = [e async for e in provider.stream("s", [], TOOLS)]
    assert [c[0] for c in models.calls] == ["gemini-3.5-flash"]


async def test_gemini_reports_the_last_error_when_every_model_fails():
    down = errors.ServerError(503, {"error": {"message": "overloaded"}})
    models = FakeGeminiModels(errors_by_model={"gemini-3.5-flash": down, "backup-1": down})
    provider = gemini(models, fallback_models=["backup-1"])
    with pytest.raises(ProviderError, match="unavailable"):
        _ = [e async for e in provider.stream("s", [], TOOLS)]
    assert provider.model == "gemini-3.5-flash"


# ---------------------------------------------------------------- factory and prices


def test_build_provider():
    assert isinstance(build_provider(Settings(llm_provider="offline")), OfflineProvider)
    claude = build_provider(Settings(llm_provider="anthropic", anthropic_api_key="k"))
    assert isinstance(claude, AnthropicProvider) and claude.model == "claude-opus-5-5"
    gem = build_provider(Settings(llm_provider="gemini", gemini_api_key="k"))
    assert isinstance(gem, GeminiProvider) and gem.model == "gemini-3.8-flash"
    assert gem.fallback_models == ["gemini-3.6-flash", "gemini-3.5-flash-lite"]
    assert gem.max_tokens == Settings().max_output_tokens


def test_cost():
    assert cost_usd("claude-haiku-5-5", Usage(1_000_000, 1_000_000)) == Decimal("0.60")
    assert cost_usd("claude-opus-5-5", Usage(24_000, 1_500)) == Decimal("0.126")
    assert cost_usd("gemini-3.5-flash", Usage(10, 10)) == 0
    # 1M cached reads at a tenth of $4 plus 1M cache writes at 1.25 x $4.
    cached = Usage(0, 0, cache_read_tokens=1_000_000, cache_write_tokens=1_000_000)
    assert cost_usd("claude-opus-5-5", cached) == Decimal("5.4")


async def test_gemini_falls_back_when_a_model_stalls(monkeypatch):
    from laboral.llm import gemini_provider

    monkeypatch.setattr(gemini_provider, "STALL_SECONDS", 0.05)
    models = FakeGeminiModels(
        [chunk([types.Part(text="hola")], finish=types.FinishReason.STOP)],
        stall_models={"gemini-3.5-flash"},
    )
    provider = gemini(models, fallback_models=["backup-1"])
    events = [e async for e in provider.stream("s", [], TOOLS)]
    assert events[0] == TextDelta("hola")
    assert provider.model == "backup-1"

    stalled = gemini(FakeGeminiModels(stall_models={"gemini-3.5-flash"}))
    with pytest.raises(ProviderError, match="stopped responding"):
        _ = [e async for e in stalled.stream("s", [], TOOLS)]


async def test_gemini_retries_the_preferred_model_after_a_while(monkeypatch):
    from laboral.llm import gemini_provider

    down = errors.ServerError(503, {"error": {"message": "overloaded"}})
    models = FakeGeminiModels(
        [chunk([types.Part(text="hola")], finish=types.FinishReason.STOP)],
        errors_by_model={"gemini-3.5-flash": down},
    )
    provider = gemini(models, fallback_models=["backup-1"])
    _ = [e async for e in provider.stream("s", [], TOOLS)]
    assert provider.model == "backup-1"
    monkeypatch.setattr(gemini_provider, "RETRY_PREFERRED_AFTER", 0)
    del models.errors_by_model["gemini-3.5-flash"]
    _ = [e async for e in provider.stream("s", [], TOOLS)]
    assert models.calls[-1][0] == "gemini-3.5-flash" and provider.model == "gemini-3.5-flash"
