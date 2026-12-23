"""Test doubles: a provider that replays fixed turns to drive the agent loop."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field

from laboral.llm.base import (
    Message,
    ProviderEvent,
    StopReason,
    TextDelta,
    ToolCall,
    ToolSpec,
    TurnComplete,
    Usage,
)
from laboral.llm.offline import chunks


@dataclass
class ScriptedTurn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: StopReason | None = None
    usage: Usage = field(default_factory=lambda: Usage(100, 20))
    error: Exception | None = None  # raised instead of answering


class ScriptedProvider:
    name = "scripted"
    model = "scripted-1"

    def __init__(self, turns: list[ScriptedTurn]) -> None:
        self.turns = list(turns)
        self.requests: list[list[Message]] = []
        self.systems: list[str] = []

    async def stream(
        self, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> AsyncIterator[ProviderEvent]:
        self.requests.append(list(messages))
        self.systems.append(system)
        turn = self.turns.pop(0) if self.turns else ScriptedTurn(text="(sin guion)")
        if turn.error is not None:
            raise turn.error
        for piece in chunks(turn.text) if turn.text else []:
            yield TextDelta(piece)
        stop: StopReason = turn.stop_reason or ("tool_use" if turn.tool_calls else "end_turn")
        yield TurnComplete(
            Message(
                role="assistant",
                text=turn.text,
                tool_calls=list(turn.tool_calls),
                provider=self.name,
                raw={"turn": turn.text},
            ),
            stop,
            turn.usage,
        )
