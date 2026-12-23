"""Gemini through the google-genai SDK, streamed, with manual function calling."""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Any

from google import genai
from google.genai import errors, types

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

NAME = "gemini"

log = logging.getLogger(__name__)


def to_gemini_contents(messages: Sequence[Message]) -> list[types.Content]:
    contents: list[types.Content] = []
    for message in messages:
        if message.role == "user":
            contents.append(types.Content(role="user", parts=[types.Part(text=message.text)]))
        elif message.role == "tool":
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=r.call_id if not r.call_id.startswith("local-") else None,
                                name=r.name,
                                response={"error": r.content}
                                if r.is_error
                                else {"result": r.content},
                            )
                        )
                        for r in message.tool_results
                    ],
                )
            )
        elif message.provider == NAME and message.raw:
            # Replaying Gemini's own parts keeps its thought signatures valid.
            contents.append(types.Content.model_validate(message.raw))
        else:
            parts = [types.Part(text=message.text)] if message.text else []
            parts += [
                types.Part(function_call=types.FunctionCall(name=c.name, args=c.arguments))
                for c in message.tool_calls
            ]
            contents.append(types.Content(role="model", parts=parts or [types.Part(text="…")]))
    return contents


class GeminiProvider:
    name = NAME

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        max_tokens: int = 8192,
        fallback_models: Sequence[str] = (),
        client: Any = None,
    ) -> None:
        self.model = model
        # Tried in order when the current model is overloaded (5xx) or out of free quota
        # (429) before it has written anything. The first one that answers becomes the
        # current model, so later requests do not wait on a model that is down.
        self.fallback_models = [m for m in fallback_models if m != model]
        self.max_tokens = max_tokens
        self._client = client or genai.Client(api_key=api_key)

    def _config(self, system: str, tools: Sequence[ToolSpec]) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=self.max_tokens,
            tools=[
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name,
                            description=t.description,
                            parameters_json_schema=t.parameters,
                        )
                        for t in tools
                    ]
                )
            ],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    async def stream(
        self, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> AsyncIterator[ProviderEvent]:
        parts: list[types.Part] = []
        usage = Usage()
        finish: str | None = None
        candidates = [self.model, *(m for m in self.fallback_models if m != self.model)]
        for index, model in enumerate(candidates):
            last = index == len(candidates) - 1
            try:
                stream = await self._client.aio.models.generate_content_stream(
                    model=model,
                    contents=to_gemini_contents(messages),
                    config=self._config(system, tools),
                )
                async for chunk in stream:
                    if (meta := chunk.usage_metadata) is not None:
                        cached = meta.cached_content_token_count or 0
                        usage = Usage(
                            (meta.prompt_token_count or 0) - cached,
                            (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0),
                            cache_read_tokens=cached,
                        )
                    if not chunk.candidates:
                        continue
                    candidate = chunk.candidates[0]
                    if candidate.finish_reason is not None:
                        finish = str(candidate.finish_reason.value)
                    for part in (candidate.content.parts if candidate.content else None) or []:
                        parts.append(part)
                        if part.text and not part.thought:
                            yield TextDelta(part.text)
            except (errors.ClientError, errors.ServerError) as exc:
                retryable = isinstance(exc, errors.ServerError) or exc.code == 429
                log.warning("gemini %s failed with %s: %s", model, exc.code, exc.message)
                if retryable and not parts and not last:
                    continue
                if isinstance(exc, errors.ServerError):
                    detail = f"{exc.code}: {exc.message[:160]}" if exc.message else str(exc.code)
                    raise ProviderError(f"Gemini is unavailable ({detail})") from exc
                if exc.code == 429:
                    raise ProviderError("Gemini quota reached; try again later") from exc
                raise ProviderError(f"Gemini rejected the request ({exc.code})") from exc
            if model != self.model:
                log.warning("gemini: switching from %s to %s", self.model, model)
                self.model = model
            break

        calls = [
            ToolCall(
                id=p.function_call.id or f"local-{uuid.uuid4().hex[:12]}",
                name=p.function_call.name or "",
                arguments=dict(p.function_call.args or {}),
            )
            for p in parts
            if p.function_call is not None
        ]
        text = "".join(p.text for p in parts if p.text and not p.thought)
        raw = types.Content(role="model", parts=parts).model_dump(mode="json", exclude_none=True)
        stop_reason: StopReason
        if finish in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"):
            stop_reason = "refusal"
        elif finish == "MAX_TOKENS":
            stop_reason = "max_tokens"
        elif finish in ("MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL", "TOO_MANY_TOOL_CALLS"):
            # Not an answer: the model tried to call a tool and the call could not be read.
            stop_reason = "error"
        elif calls:
            stop_reason = "tool_use"
        else:
            stop_reason = "end_turn"
        yield TurnComplete(
            message=Message(role="assistant", text=text, tool_calls=calls, provider=NAME, raw=raw),
            stop_reason=stop_reason,
            usage=usage,
        )
