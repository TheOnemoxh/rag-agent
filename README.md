# Laboral CO

[![CI](https://github.com/TheOnemoxh/rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/TheOnemoxh/rag-agent/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776ab)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)
![PostgreSQL 16 + pgvector](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791)
![React 19](https://img.shields.io/badge/React-19-149eca)

**Laboral CO is an AI agent that answers questions about Colombian labor law and shows its work.** Every legal statement cites the exact article it rests on, every citation opens the official text, and every peso in a severance or final-pay calculation comes from a deterministic calculator, never from the model.

It is a retrieval-augmented agent built without an agent framework: a hand-written tool loop over a provider-neutral interface (Claude, Gemini, or a no-model mode), hybrid search over the Código Sustantivo del Trabajo in PostgreSQL, answers streamed token by token, and an evaluation suite that runs in CI so a change to the prompt or the search cannot quietly make answers worse.

<!-- demo GIF: docs/img/demo.gif -->

## Highlights

| Area | What it does | How |
| --- | --- | --- |
| **Corpus** | The official text, kept current | A [parser](backend/laboral/corpus/parser.py) for the Senate's consolidated codes: one record per article with its Libro > Título > Capítulo path, repeal status and the editorial "notas de vigencia"; snapshots are committed as JSON so ingestion never needs the network |
| **Search** | Finds the right article for how people actually ask | Article-level chunks, multilingual embeddings in pgvector (HNSW) and Spanish full-text search with accent folding, fused with Reciprocal Rank Fusion; an explicit "artículo 64" in the question is matched exactly and weighted up |
| **Agent** | Looks things up before it answers | A [tool loop](backend/laboral/agent.py) with six tools: search the law, read an article, compute final pay, compute severance, count business days with Colombian holidays, look up the minimum wage of any year |
| **Citation check** | No invented articles | The agent may only cite articles its tools returned during that answer; anything else is stripped from the sources and shown struck through in the UI |
| **Calculators** | Exact pesos | [Cesantías, interest, prima, vacations and art. 64 severance](backend/laboral/tools/calculators.py) on the 360-day commercial year, with the transport allowance rule and the minimum wage tables from 2020 to 2026; each line carries its formula and legal basis |
| **Streaming** | Answers appear as they are written | Server-sent events carry tokens, tool calls, tool results and verified citations; the UI renders calculations as a payslip while the model is still writing |
| **Providers** | Swap the model with one variable | Adapters for the Anthropic and Google SDKs behind one interface, with the provider's raw turns stored so conversations replay exactly; a no-model mode returns the most relevant articles when no key is configured or the daily budget is spent |
| **Evaluation** | Quality you can measure | Retrieval metrics (recall@k, MRR, nDCG) per search strategy on 63 labelled questions, and an agent evaluation for citation recall, tool choice, exact amounts, refusals and LLM-judged faithfulness |
| **Cost control** | Safe to leave public | Per-IP rate limits, question length caps, a daily token budget with automatic fallback, per-question cost and latency traces |

## Architecture

```mermaid
flowchart LR
    U[Browser] -->|POST /api/chat| W[nginx]
    W -->|SSE| A[FastAPI]
    A --> L{Agent loop}
    L -->|stream| P[LLM provider<br/>Claude / Gemini / offline]
    L --> T[Tools]
    T --> S[(PostgreSQL<br/>pgvector + FTS)]
    T --> C[Calculators<br/>wage tables, holidays]
    L -->|verified citations| A
    A --> R[(Traces:<br/>tokens, cost, steps)]
    I[Ingestion] -->|article chunks + embeddings| S
    G[Senate pages] -->|parse| J[corpus JSON] --> I
```

One question goes through the loop like this:

1. The model receives the question, the conversation so far and the tool definitions.
2. It calls `search_law` (and often `get_article` or a calculator). Tool results go back to the model and, at the same time, stream to the browser.
3. It writes the answer citing labels such as `[CST-64]`. Labels the tools never returned are rejected.
4. The trace (steps, tokens, cost, latency) is stored, and the conversation is saved for the next turn.

## Evaluation

Run `laboral eval retrieval` and `laboral eval agent` (see [the dataset](backend/data/eval/dataset.yaml)). The retrieval gate in CI fails the build if hybrid recall@5 drops below 0.85.

<!-- results table: filled from data/eval/retrieval.json and agent.json -->

## Running it locally

```bash
cp .env.example .env          # optional: set LABORAL_LLM_PROVIDER and your own API key
docker compose up --build     # postgres, migrations, ingestion, API and web
```

Open http://localhost:8080. Without a key the app runs in no-model mode and answers with the most relevant articles. With `LABORAL_LLM_PROVIDER=gemini` and a Google AI Studio key, or `anthropic` and an Anthropic key, it writes full answers. Keys are read from the environment only and never reach the browser.

### Development without Docker

```bash
cd backend
uv sync --extra local-embeddings
uv run alembic upgrade head
uv run laboral ingest                         # embeds data/corpus/*.json
uv run laboral api                            # http://localhost:8000
uv run laboral ask "¿Cuántos días de vacaciones tengo por año?"

cd ../frontend
npm install && npm run dev                    # http://localhost:5173
```

Refreshing the corpus: `laboral corpus fetch` downloads the official pages and `laboral corpus build` writes the JSON snapshot.

## Tests

| Suite | Command |
| --- | --- |
| Backend (unit and integration against PostgreSQL) | `uv run pytest --cov=laboral` |
| Frontend | `npm test` |
| Lint and types | `uv run ruff check . && uv run mypy laboral`, `npm run lint && npm run typecheck` |
| End to end | `docker compose up -d --build && scripts/smoke.sh` |

The agent is tested with a scripted provider that replays fixed model turns, so tool routing, citation checking, error handling and streaming are covered without calling a paid API.

## Project structure

```
backend/
  laboral/
    corpus/       fetch, parse and snapshot the official texts
    tools/        tool registry, calculators, wage tables, holidays
    llm/          provider interface and the Anthropic, Gemini and offline adapters
    api/          FastAPI app, SSE streaming, rate limits, metrics
    eval/         retrieval and agent evaluation
    agent.py      the tool loop and citation check
    retrieval.py  vector, full-text and hybrid search
  data/           corpus snapshot and evaluation dataset
  alembic/        database migrations
frontend/         React app (ask, traces, evaluation)
```

## Disclaimer

This is a portfolio project. Its answers are general information based on the published law and do not replace advice from a lawyer.

## Author

Samuel David Molina Romero · [GitHub](https://github.com/TheOnemoxh)
