"""The agent loop, written by hand: model turn, tool calls, repeat, then validate citations."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any

from sqlalchemy import select

from laboral.config import local_today
from laboral.llm import cost_usd
from laboral.llm.base import (
    LLMProvider,
    Message,
    ProviderError,
    TextDelta,
    ToolResult,
    ToolSpec,
    TurnComplete,
    Usage,
)
from laboral.models import Article
from laboral.prompts import SYSTEM_PROMPT
from laboral.tools.registry import TOOLS, ToolContext, run_tool

log = logging.getLogger(__name__)

LAST_STEP_NOTE = (
    "\n\nEste es tu último paso: responde ya con la información que obtuviste, "
    "sin llamar más herramientas."
)

CITATION = re.compile(r"\[([A-Z][A-Z0-9_]*-\d+[A-Z]?)\]")


@dataclass
class AgentEvent:
    type: str  # step | token | tool_call | tool_result | citations | error | done
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentRun:
    """What the loop did, for the trace and the stored conversation."""

    messages: list[Message] = field(default_factory=list)  # new messages of this turn
    answer: str = ""
    status: str = "ok"
    steps: list[dict[str, Any]] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    cost: Decimal = Decimal(0)
    citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    latency_ms: int = 0


def tool_specs() -> list[ToolSpec]:
    return [ToolSpec(t.name, t.description, t.schema()) for t in TOOLS.values()]


def cited_labels(text: str) -> list[str]:
    return list(dict.fromkeys(CITATION.findall(text)))


async def run_agent(
    provider: LLMProvider,
    ctx: ToolContext,
    history: list[Message],
    question: str,
    run: AgentRun,
    *,
    max_steps: int = 6,
    today: date | None = None,
) -> AsyncIterator[AgentEvent]:
    started = time.perf_counter()
    system = SYSTEM_PROMPT.format(today=(today or local_today()).isoformat())
    specs = tool_specs()
    user = Message(role="user", text=question)
    messages = [*history, user]
    run.messages.append(user)
    allowed: set[str] = set()
    answer_parts: list[str] = []

    for step in range(1, max_steps + 1):
        last = step == max_steps
        yield AgentEvent("step", {"n": step})
        model_started = time.perf_counter()
        completed: TurnComplete | None = None
        try:
            async for event in provider.stream(
                system + LAST_STEP_NOTE if last else system, messages, specs
            ):
                if isinstance(event, TextDelta):
                    yield AgentEvent("token", {"text": event.text})
                else:
                    completed = event
        except ProviderError as exc:
            run.status = "error"
            yield AgentEvent("error", {"message": str(exc)})
            break
        except Exception:
            # Anything else (network, SDK bugs) must still end the stream with a trace.
            log.exception("model call failed")
            run.status = "error"
            yield AgentEvent("error", {"message": "Error interno al consultar el modelo."})
            break
        if completed is None:  # pragma: no cover - providers always finish a turn
            run.status = "error"
            yield AgentEvent("error", {"message": "the model ended without a response"})
            break

        assistant = completed.message
        messages.append(assistant)
        run.messages.append(assistant)
        run.usage.input_tokens += completed.usage.input_tokens
        run.usage.output_tokens += completed.usage.output_tokens
        run.usage.cache_read_tokens += completed.usage.cache_read_tokens
        run.usage.cache_write_tokens += completed.usage.cache_write_tokens
        run.steps.append(
            {
                "type": "model",
                "step": step,
                "stop_reason": completed.stop_reason,
                "input_tokens": completed.usage.input_tokens,
                "output_tokens": completed.usage.output_tokens,
                "ms": round((time.perf_counter() - model_started) * 1000),
            }
        )
        if assistant.text:
            answer_parts.append(assistant.text)

        if completed.stop_reason == "refusal":
            run.status = "refused"
            yield AgentEvent("error", {"message": "El modelo declinó responder esta solicitud."})
            break
        if completed.stop_reason == "error":
            run.status = "error"
            yield AgentEvent(
                "error", {"message": "El modelo devolvió una llamada a herramienta inválida."}
            )
            break
        if completed.stop_reason == "max_tokens":
            run.status = "truncated"
            yield AgentEvent("error", {"message": "La respuesta del modelo quedó truncada."})
            break
        if not assistant.tool_calls:
            break
        if last:
            # Running tools now would spend time and tokens on results nobody reads.
            run.status = "error"
            yield AgentEvent("error", {"message": f"Se alcanzó el límite de {max_steps} pasos."})
            break

        results: list[ToolResult] = []
        for call in assistant.tool_calls:
            yield AgentEvent(
                "tool_call", {"id": call.id, "name": call.name, "arguments": call.arguments}
            )
            tool_started = time.perf_counter()
            output = await run_tool(ctx, call.name, call.arguments)
            allowed.update(output.sources)
            results.append(ToolResult(call.id, call.name, output.content, output.is_error))
            run.steps.append(
                {
                    "type": "tool",
                    "step": step,
                    "name": call.name,
                    "arguments": call.arguments,
                    "is_error": output.is_error,
                    "sources": output.sources,
                    "ms": round((time.perf_counter() - tool_started) * 1000),
                }
            )
            yield AgentEvent(
                "tool_result",
                {
                    "id": call.id,
                    "name": call.name,
                    "is_error": output.is_error,
                    "data": output.data if not output.is_error else {"error": output.content},
                },
            )
        tool_message = Message(role="tool", tool_results=results)
        messages.append(tool_message)
        run.messages.append(tool_message)

    run.answer = "\n\n".join(answer_parts).strip()
    cited = cited_labels(run.answer)
    run.citations = [label for label in cited if label in allowed]
    run.invalid_citations = [label for label in cited if label not in allowed]
    sources = []
    if run.citations:
        rows = await ctx.session.scalars(select(Article).where(Article.label.in_(run.citations)))
        by_label = {a.label: a for a in rows}
        sources = [
            {
                "id": label,
                "title": by_label[label].title,
                "path": by_label[label].path,
                "status": by_label[label].status,
                "url": by_label[label].url,
            }
            for label in run.citations
            if label in by_label
        ]
    yield AgentEvent("citations", {"sources": sources, "invalid": run.invalid_citations})

    run.cost = cost_usd(provider.model, run.usage)
    run.latency_ms = round((time.perf_counter() - started) * 1000)
    yield AgentEvent(
        "done",
        {
            "status": run.status,
            "input_tokens": run.usage.input_tokens,
            "output_tokens": run.usage.output_tokens,
            "cost_usd": float(run.cost),
            "latency_ms": run.latency_ms,
            "provider": provider.name,
            "model": provider.model,
        },
    )
