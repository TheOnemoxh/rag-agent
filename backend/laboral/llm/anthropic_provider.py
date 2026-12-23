"""Claude through the official Anthropic SDK, streamed, with adaptive thinking."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

import anthropic

from laboral.llm.base import (
    Message,
    ProviderError,
    ProviderEvent,
    StopReason,
    TextDelta,
    ToolCall,
    ToolSpec,
    TurnComplete,
    Usage,
)

NAME = "anthropic"
# Models that accept the server-side refusal fallback (Haiku has none).
_FALLBACK_MODELS = ("claude-fable-5", "claude-opus-5", "claude-sonnet-5-5")
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_MAX_JSON_RETRIES = 2


def to_anthropic_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Neutral transcript -> Messages API ``messages``. Claude's own turns replay verbatim."""
    result: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "user":
            result.append({"role": "user", "content": message.text})
        elif message.role == "tool":
            result.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": r.call_id,
                            "content": r.content,
                            "is_error": r.is_error,
                        }
                        for r in message.tool_results
                    ],
                }
            )
        elif message.provider == NAME and message.raw:
            result.append({"role": "assistant", "content": message.raw})
        else:
            blocks: list[dict[str, Any]] = []
            if message.text:
                blocks.append({"type": "text", "text": message.text})
            blocks += [
                {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                for c in message.tool_calls
            ]
            result.append(
                {"role": "assistant", "content": blocks or [{"type": "text", "text": "…"}]}
            )
    return result


class AnthropicProvider:
    name = NAME

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        effort: str = "medium",
        max_tokens: int = 16000,
        client: Any = None,
    ) -> None:
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        # With no key the SDK falls back to ANTHROPIC_API_KEY or an `ant auth login` profile.
        self._client = client or anthropic.AsyncAnthropic(api_key=api_key)

    def _request(
        self, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": to_anthropic_messages(messages),
            "tools": [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                    "eager_input_streaming": True,
                }
                for t in tools
            ],
            # Caches the system prompt, tools and conversation so far: each agent step
            # re-sends them, and cached reads cost a tenth of the input price.
            "cache_control": {"type": "ephemeral"},
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.effort},
        }
        if self.model.startswith(_FALLBACK_MODELS):
            request["betas"] = [_FALLBACK_BETA]
            request["fallbacks"] = "default"
        return request

    async def stream(
        self, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> AsyncIterator[ProviderEvent]:
        request = self._request(system, messages, tools)
        for attempt in range(_MAX_JSON_RETRIES + 1):
            emitted = False
            try:
                async with self._client.beta.messages.stream(**request) as stream:
                    event: Any
                    async for event in stream:
                        if event.type == "text":
                            emitted = True
                            yield TextDelta(event.text)
                    final = await stream.get_final_message()
                break
            except ValueError:
                # Eager input streaming hands over unvalidated tool JSON; the SDK raises when
                # it cannot parse it at all. Re-issue the turn unless text already went out.
                if emitted or attempt == _MAX_JSON_RETRIES:
                    raise ProviderError("the model produced an unreadable tool call") from None
            except anthropic.AuthenticationError as exc:
                raise ProviderError("Anthropic rejected the API key") from exc
            except anthropic.RateLimitError as exc:
                raise ProviderError("Anthropic rate limit reached; try again shortly") from exc
            except anthropic.APIStatusError as exc:
                raise ProviderError(f"Anthropic API error ({exc.status_code})") from exc
            except anthropic.APIConnectionError as exc:
                raise ProviderError("could not reach the Anthropic API") from exc

        blocks: list[Any] = list(final.content)
        raw = [block.model_dump(mode="json", exclude_none=True) for block in blocks]
        text = "".join(b.text for b in blocks if b.type == "text")
        calls = [
            ToolCall(id=b.id, name=b.name, arguments=b.input if isinstance(b.input, dict) else {})
            for b in blocks
            if b.type == "tool_use"
        ]
        stop = final.stop_reason
        stop_reason: StopReason
        if stop == "refusal":
            stop_reason = "refusal"
        elif stop == "max_tokens":
            stop_reason = "max_tokens"
        elif calls:
            stop_reason = "tool_use"
        else:
            stop_reason = "end_turn"
        yield TurnComplete(
            message=Message(role="assistant", text=text, tool_calls=calls, provider=NAME, raw=raw),
            stop_reason=stop_reason,
            usage=Usage(
                final.usage.input_tokens or 0,
                final.usage.output_tokens or 0,
                cache_read_tokens=final.usage.cache_read_input_tokens or 0,
                cache_write_tokens=final.usage.cache_creation_input_tokens or 0,
            ),
        )
