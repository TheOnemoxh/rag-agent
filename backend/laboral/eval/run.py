"""Evaluation: retrieval metrics on every push, full-agent checks on demand.

The dataset is hand-written: every question lists the article ids a correct answer
must rest on, and calculation questions carry the exact amount in pesos.
"""

from __future__ import annotations

import asyncio
import json
import math
import statistics
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

from laboral import retrieval
from laboral.agent import AgentRun, run_agent
from laboral.config import get_settings
from laboral.db import get_engine, get_sessionmaker
from laboral.embeddings import Embedder, build_embedder
from laboral.llm import build_provider
from laboral.llm.base import LLMProvider, Message, TextDelta, TurnComplete
from laboral.tools.registry import ToolContext

STRATEGIES: tuple[retrieval.Strategy, ...] = ("vector", "fulltext", "hybrid", "vector_exact")
KS = (1, 3, 5, 10)


class EvalItem(BaseModel):
    id: str
    question: str
    kind: Literal["concept", "article", "calculation", "out_of_scope"] = "concept"
    expected: list[str] = []
    expected_tool: str | None = None
    expected_amount: int | None = None


def load_dataset(path: Path) -> list[EvalItem]:
    return [EvalItem.model_validate(item) for item in yaml.safe_load(path.read_text("utf-8"))]


def recall_at(ranked: list[str], expected: list[str], k: int) -> float:
    return len(set(ranked[:k]) & set(expected)) / len(expected)


def reciprocal_rank(ranked: list[str], expected: list[str]) -> float:
    for rank, label in enumerate(ranked, start=1):
        if label in expected:
            return 1 / rank
    return 0.0


def ndcg_at(ranked: list[str], expected: list[str], k: int) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, label in enumerate(ranked[:k]) if label in expected)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(expected), k)))
    return dcg / ideal if ideal else 0.0


async def retrieval_eval(
    dataset: Path, output: Path | None, embedder: Embedder | None = None
) -> dict[str, Any]:
    settings = get_settings()
    embedder = embedder or build_embedder(settings)
    items = [i for i in load_dataset(dataset) if i.expected and i.kind != "out_of_scope"]
    per_question: list[dict[str, Any]] = []
    totals: dict[str, dict[str, list[float]]] = {s: {} for s in STRATEGIES}

    async with get_sessionmaker()() as session:
        corpus = await retrieval.corpus_stats(session)
        for item in items:
            row: dict[str, Any] = {
                "id": item.id,
                "question": item.question,
                "expected": item.expected,
            }
            for strategy in STRATEGIES:
                started = time.perf_counter()
                hits = await retrieval.search(
                    session,
                    embedder,
                    item.question,
                    top_k=10,
                    strategy=strategy,
                    rrf_k=settings.rrf_k,
                )
                elapsed = (time.perf_counter() - started) * 1000
                ranked = [h.label for h in hits]
                scores = {f"recall@{k}": recall_at(ranked, item.expected, k) for k in KS}
                scores["mrr"] = reciprocal_rank(ranked, item.expected)
                scores["ndcg@10"] = ndcg_at(ranked, item.expected, 10)
                scores["latency_ms"] = elapsed
                for name, value in scores.items():
                    totals[strategy].setdefault(name, []).append(value)
                row[strategy] = {"top5": ranked[:5], "rank": _first_rank(ranked, item.expected)}
            per_question.append(row)

    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "embedding_model": embedder.name,
        "corpus": corpus,
        "questions": len(items),
        "strategies": {
            strategy: {
                name: round(
                    statistics.median(values) if name == "latency_ms" else statistics.fmean(values),
                    3,
                )
                for name, values in metrics.items()
            }
            for strategy, metrics in totals.items()
        },
        "per_question": per_question,
    }
    if output is not None:
        await asyncio.to_thread(write_report, output, report)
    await get_engine().dispose()
    return report


def _aggregate(name: str, values: list[float]) -> float:
    """Latency is reported as a median; quality metrics as means."""
    value = statistics.median(values) if name == "latency_ms" else statistics.fmean(values)
    return round(value, 3)


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8")


def _first_rank(ranked: list[str], expected: list[str]) -> int | None:
    return next((i for i, label in enumerate(ranked, start=1) if label in expected), None)


def format_retrieval(report: dict[str, Any]) -> str:
    lines = [
        f"Retrieval evaluation: {report['questions']} questions, "
        f"embeddings {report['embedding_model']}",
        "",
        "| Strategy | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 latency |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for strategy, m in report["strategies"].items():
        lines.append(
            f"| {strategy} | {m['recall@1']:.2f} | {m['recall@5']:.2f} | {m['recall@10']:.2f} "
            f"| {m['mrr']:.2f} | {m['ndcg@10']:.2f} | {m['latency_ms']:.0f} ms |"
        )
    return "\n".join(lines)


JUDGE_PROMPT = """Eres un evaluador estricto. Recibes una pregunta, los textos legales que el asistente consultó y su respuesta.
Decide si cada afirmación jurídica de la respuesta está sustentada por los textos. Ignora el formato y el tono.
Responde solo con JSON: {"faithful": true|false, "unsupported": ["afirmación sin sustento", ...]}"""  # noqa: E501


async def judge_faithfulness(
    judge: LLMProvider, question: str, sources: list[str], answer: str
) -> dict[str, Any]:
    prompt = (
        f"Pregunta:\n{question}\n\nTextos consultados:\n"
        + "\n---\n".join(sources)[:20000]
        + f"\n\nRespuesta del asistente:\n{answer}"
    )
    text = ""
    async for event in judge.stream(JUDGE_PROMPT, [Message(role="user", text=prompt)], []):
        if isinstance(event, TextDelta):
            text += event.text
        elif isinstance(event, TurnComplete) and not text:
            text = event.message.text
    start, end = text.find("{"), text.rfind("}")
    try:
        verdict = json.loads(text[start : end + 1])
        return {
            "faithful": bool(verdict.get("faithful")),
            "unsupported": verdict.get("unsupported", []),
        }
    except (ValueError, AttributeError):
        return {"faithful": None, "unsupported": [], "error": "unparseable judge output"}


def _amount_found(run: AgentRun, expected: int) -> bool:
    """The exact figure must come out of a calculator call, and appear in the answer."""
    digits = run.answer.replace(".", "").replace(",", "").replace(" ", "")
    return str(expected) in digits


async def agent_eval(
    dataset: Path, output: Path, limit: int | None = None, *, judge: bool = True
) -> dict[str, Any]:
    settings = get_settings()
    provider = build_provider(settings)
    embedder = build_embedder(settings)
    items = load_dataset(dataset)[: limit or None]
    rows: list[dict[str, Any]] = []
    async with get_sessionmaker()() as session:
        for item in items:
            run = AgentRun()
            ctx = ToolContext(session, embedder, settings.retrieval_top_k)
            async for _ in run_agent(
                provider, ctx, [], item.question, run, max_steps=settings.max_agent_steps
            ):
                pass
            tools = [s["name"] for s in run.steps if s["type"] == "tool"]
            row: dict[str, Any] = {
                "id": item.id,
                "kind": item.kind,
                "status": run.status,
                "citations": run.citations,
                "invalid_citations": run.invalid_citations,
                "tools": tools,
                "input_tokens": run.usage.input_tokens,
                "output_tokens": run.usage.output_tokens,
                "cost_usd": float(run.cost),
                "latency_ms": run.latency_ms,
            }
            if item.kind == "out_of_scope":
                row["declined_correctly"] = not run.citations
            elif item.expected:
                row["citation_recall"] = len(set(run.citations) & set(item.expected)) / len(
                    item.expected
                )
            if item.expected_tool:
                row["tool_used"] = item.expected_tool in tools
            if item.expected_amount is not None:
                row["amount_correct"] = _amount_found(run, item.expected_amount)
            if judge and run.answer and item.kind != "out_of_scope":
                sources = [
                    r.content
                    for m in run.messages
                    if m.role == "tool"
                    for r in m.tool_results
                    if not r.is_error
                ]
                row["judge"] = await judge_faithfulness(
                    provider, item.question, sources, run.answer
                )
            rows.append(row)

    def mean(key: str) -> float | None:
        values = [float(r[key]) for r in rows if key in r and r[key] is not None]
        return round(statistics.fmean(values), 3) if values else None

    judged = [
        r["judge"]["faithful"] for r in rows if r.get("judge", {}).get("faithful") is not None
    ]
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "provider": provider.name,
        "model": provider.model,
        "questions": len(rows),
        "summary": {
            "citation_recall": mean("citation_recall"),
            "tool_selection": mean("tool_used"),
            "amount_accuracy": mean("amount_correct"),
            "declined_out_of_scope": mean("declined_correctly"),
            "faithfulness": round(sum(judged) / len(judged), 3) if judged else None,
            "invalid_citations": sum(len(r["invalid_citations"]) for r in rows),
            "errors": sum(1 for r in rows if r["status"] != "ok"),
            "total_cost_usd": float(sum(Decimal(str(r["cost_usd"])) for r in rows)),
            "median_latency_ms": statistics.median([r["latency_ms"] for r in rows]) if rows else 0,
        },
        "per_question": rows,
    }
    await asyncio.to_thread(write_report, output, report)
    await get_engine().dispose()
    return report


def format_agent(report: dict[str, Any]) -> str:
    s = report["summary"]
    return "\n".join(
        [
            f"Agent evaluation: {report['questions']} questions, "
            f"{report['provider']} {report['model']}",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            *(f"| {name} | {value} |" for name, value in s.items()),
        ]
    )
