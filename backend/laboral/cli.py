"""Command line: ``laboral corpus fetch|build``, ``laboral ingest``, ``laboral api``,
``laboral ask``, ``laboral eval retrieval|agent``."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from laboral.config import DATA_DIR, get_settings


def _corpus(args: argparse.Namespace) -> int:
    from laboral.corpus import fetch

    raw_dir = Path(args.raw_dir)
    if args.action == "fetch":
        counts, errors = fetch.fetch_all(raw_dir)
        print(json.dumps({"pages": counts, "errors": errors}, ensure_ascii=False))
        return 1 if errors else 0
    else:
        counts = fetch.build_all(raw_dir, get_settings().corpus_dir)
        print(json.dumps({"articles": counts}))
    return 0


async def _ingest_async() -> int:
    from laboral.db import get_engine, get_sessionmaker
    from laboral.embeddings import build_embedder
    from laboral.ingest import ingest_corpus

    settings = get_settings()
    embedder = build_embedder(settings)
    async with get_sessionmaker()() as session:
        report = await ingest_corpus(session, settings.corpus_dir, embedder)
    await get_engine().dispose()
    print(json.dumps(report.__dict__))
    return 0


async def _ask_async(question: str) -> int:
    from laboral.agent import AgentRun, run_agent
    from laboral.db import get_engine, get_sessionmaker
    from laboral.embeddings import build_embedder
    from laboral.llm import build_provider
    from laboral.tools.registry import ToolContext

    settings = get_settings()
    provider = build_provider(settings)
    async with get_sessionmaker()() as session:
        ctx = ToolContext(session, build_embedder(settings), settings.retrieval_top_k)
        run = AgentRun()
        async for event in run_agent(
            provider, ctx, [], question, run, max_steps=settings.max_agent_steps
        ):
            if event.type == "token":
                print(event.data["text"], end="", flush=True)
            elif event.type == "tool_call":
                arguments = json.dumps(event.data["arguments"], ensure_ascii=False)
                print(f"\n→ {event.data['name']}({arguments})")
            elif event.type in ("citations", "done", "error"):
                print(f"\n[{event.type}] {json.dumps(event.data, ensure_ascii=False)}")
    await get_engine().dispose()
    return 0 if run.status == "ok" else 1


def _eval(args: argparse.Namespace) -> int:
    from laboral import retrieval
    from laboral.eval import run as eval_run

    output = Path(args.output or DATA_DIR / "eval" / f"{args.kind}.json")
    if args.kind == "retrieval":
        report = asyncio.run(eval_run.retrieval_eval(Path(args.dataset), output))
        print(eval_run.format_retrieval(report))
        threshold = args.min_recall
        default = report["strategies"][retrieval.DEFAULT_STRATEGY]
        if threshold is not None and default["recall@5"] < threshold:
            print(f"{retrieval.DEFAULT_STRATEGY} recall@5 below {threshold}", file=sys.stderr)
            return 1
        return 0
    report = asyncio.run(eval_run.agent_eval(Path(args.dataset), output, args.limit))
    print(eval_run.format_agent(report))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=get_settings().log_level, format="%(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(prog="laboral")
    sub = parser.add_subparsers(dest="command", required=True)

    corpus = sub.add_parser("corpus", help="download and parse the official texts")
    corpus.add_argument("action", choices=["fetch", "build"])
    corpus.add_argument("--raw-dir", default=str(DATA_DIR / "raw"))

    sub.add_parser("ingest", help="load the corpus snapshot into PostgreSQL")

    api = sub.add_parser("api", help="run the HTTP API")
    api.add_argument("--host", default="0.0.0.0")  # noqa: S104 - container entrypoint
    api.add_argument("--port", type=int, default=8000)

    ask = sub.add_parser("ask", help="ask the agent one question from the terminal")
    ask.add_argument("question")

    evaluation = sub.add_parser("eval", help="run the evaluation suite")
    evaluation.add_argument("kind", choices=["retrieval", "agent"])
    evaluation.add_argument("--dataset", default=str(DATA_DIR / "eval" / "dataset.yaml"))
    evaluation.add_argument("--output", default=None, help="defaults to data/eval/<kind>.json")
    evaluation.add_argument("--min-recall", type=float, default=None)
    evaluation.add_argument("--limit", type=int, default=None)

    args = parser.parse_args(argv)
    if args.command == "corpus":
        return _corpus(args)
    if args.command == "ingest":
        return asyncio.run(_ingest_async())
    if args.command == "ask":
        return asyncio.run(_ask_async(args.question))
    if args.command == "eval":
        return _eval(args)

    import uvicorn

    uvicorn.run(
        "laboral.api.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        proxy_headers=True,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
