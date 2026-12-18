"""Gemini through the google-genai SDK, streamed, with manual function calling."""

from __future__ import annotations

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
        client: Any = None,
    ) -> None:
        self.model = model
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
        try:
            stream = await self._client.aio.models.generate_content_stream(
                model=self.model,
                contents=to_gemini_contents(messages),
                config=self._config(system, tools),
            )
            async for chunk in stream:
                if chunk.usage_metadata is not None:
                    usage = Usage(
                        chunk.usage_metadata.prompt_token_count or 0,
                        (chunk.usage_metadata.candidates_token_count or 0)
                        + (chunk.usage_metadata.thoughts_token_count or 0),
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
        except errors.ClientError as exc:
            if exc.code == 429:
                raise ProviderError("Gemini quota reached; try again later") from exc
            raise ProviderError(f"Gemini rejected the request ({exc.code})") from exc
        except errors.ServerError as exc:
            raise ProviderError(f"Gemini is unavailable ({exc.code})") from exc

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
        elif calls:
            stop_reason = "tool_use"
        else:
            stop_reason = "end_turn"
        yield TurnComplete(
            message=Message(role="assistant", text=text, tool_calls=calls, provider=NAME, raw=raw),
            stop_reason=stop_reason,
            usage=usage,
        )
