"""A provider-neutral view of a tool-using chat model.

The agent loop only speaks these types. Each adapter translates them to its SDK and
keeps the provider's own representation of every assistant turn in ``raw``, so the
next request replays it byte for byte (reasoning blocks and signatures included).
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolResult:
    call_id: str
    name: str
    content: str
    is_error: bool = False


@dataclass
class Message:
    role: Literal["user", "assistant", "tool"]
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    provider: str | None = None  # which adapter produced ``raw``
    raw: Any = None

    def to_json(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "text": self.text,
            "tool_calls": [c.__dict__ for c in self.tool_calls],
            "tool_results": [r.__dict__ for r in self.tool_results],
            "provider": self.provider,
            "raw": self.raw,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Message:
        return cls(
            role=data["role"],
            text=data.get("text", ""),
            tool_calls=[ToolCall(**c) for c in data.get("tool_calls", [])],
            tool_results=[ToolResult(**r) for r in data.get("tool_results", [])],
            provider=data.get("provider"),
            raw=data.get("raw"),
        )


@dataclass
class Usage:
    input_tokens: int = 0  # not counting cached tokens
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


@dataclass
class TextDelta:
    text: str


StopReason = Literal["end_turn", "tool_use", "max_tokens", "refusal", "error"]


@dataclass
class TurnComplete:
    message: Message  # the assistant turn, with tool calls and raw provider content
    stop_reason: StopReason
    usage: Usage


ProviderEvent = TextDelta | TurnComplete


class LLMProvider(Protocol):
    name: str
    model: str

    def stream(
        self, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> AsyncIterator[ProviderEvent]:
        """Run one model turn: yield text as it arrives, then exactly one TurnComplete."""
        ...


class ProviderError(RuntimeError):
    """The provider failed in a way the user should hear about (auth, quota, outage)."""
