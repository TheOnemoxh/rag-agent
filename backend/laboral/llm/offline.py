"""Providers that need no API key.

* ``OfflineProvider`` keeps the demo useful with no key or after the daily budget runs
  out: it searches the law and answers with the most relevant articles, cited.
* ``ScriptedProvider`` replays fixed turns; the tests use it to drive the agent loop.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from laboral.llm.base import (
    Message,
    ProviderEvent,
    TextDelta,
    ToolCall,
    ToolSpec,
    TurnComplete,
    Usage,
)
from laboral.retrieval import article_refs


def _current_turn(messages: Sequence[Message]) -> tuple[str, list[Message]]:
    """The latest user question and everything the agent did after it."""
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].role == "user":
            return messages[index].text, list(messages[index + 1 :])
    return "", []


def _chunks(text: str, size: int = 24) -> list[str]:
    return re.findall(rf".{{1,{size}}}(?:\s|$)|.+", text, flags=re.DOTALL) or [text]


class OfflineProvider:
    name = "offline"
    model = "retrieval-only"

    async def stream(
        self, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> AsyncIterator[ProviderEvent]:
        question, done = _current_turn(messages)
        results = [r for m in done if m.role == "tool" for r in m.tool_results]
        if not results:
            refs = article_refs(question)
            call = (
                ToolCall("offline-1", "get_article", {"number": refs[0]})
                if refs
                else ToolCall("offline-1", "search_law", {"query": question[:300]})
            )
            yield TurnComplete(
                Message(role="assistant", tool_calls=[call], provider=self.name),
                "tool_use",
                Usage(),
            )
            return

        articles: list[dict[str, Any]] = []
        for result in results:
            if result.is_error:
                continue
            payload = json.loads(result.content)
            articles += payload.get("results", []) or ([payload] if "id" in payload else [])
        if articles:
            lines = [
                "Estoy en modo sin modelo de lenguaje, así que no redacto una respuesta: "
                "estos son los artículos más relevantes para tu pregunta.\n"
            ]
            for article in articles[:4]:
                snippet = article["text"][:220].rsplit(" ", 1)[0]
                lines.append(f"- **{article['title']}** [{article['id']}]: {snippet}…")
            text = "\n".join(lines)
        else:
            text = "No encontré artículos relacionados con tu pregunta en el corpus."
        for piece in _chunks(text):
            yield TextDelta(piece)
        yield TurnComplete(
            Message(role="assistant", text=text, provider=self.name), "end_turn", Usage()
        )


@dataclass
class ScriptedTurn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str | None = None
    usage: Usage = field(default_factory=lambda: Usage(100, 20))


class ScriptedProvider:
    name = "scripted"
    model = "scripted-1"

    def __init__(self, turns: list[ScriptedTurn]) -> None:
        self.turns = list(turns)
        self.requests: list[list[Message]] = []

    async def stream(
        self, system: str, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> AsyncIterator[ProviderEvent]:
        self.requests.append(list(messages))
        turn = self.turns.pop(0) if self.turns else ScriptedTurn(text="(sin guion)")
        for piece in _chunks(turn.text) if turn.text else []:
            yield TextDelta(piece)
        stop = turn.stop_reason or ("tool_use" if turn.tool_calls else "end_turn")
        yield TurnComplete(
            Message(
                role="assistant",
                text=turn.text,
                tool_calls=list(turn.tool_calls),
                provider=self.name,
                raw={"turn": turn.text},
            ),
            stop,  # type: ignore[arg-type]
            turn.usage,
        )
