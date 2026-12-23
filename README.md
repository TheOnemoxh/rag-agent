# Laboral CO

[![CI](https://github.com/TheOnemoxh/rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/TheOnemoxh/rag-agent/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776ab)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)
![PostgreSQL 16 + pgvector](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791)
![React 19](https://img.shields.io/badge/React-19-149eca)

**Laboral CO is an AI agent that answers questions about Colombian labor law and shows its work.** Every legal statement cites the exact article it rests on, every citation opens the official text, and every peso in a severance or final-pay calculation comes from a deterministic calculator, never from the model.

It is a retrieval-augmented agent built without an agent framework: a hand-written tool loop over a provider-neutral interface (Claude, Gemini, or a no-model mode), hybrid search over the Código Sustantivo del Trabajo in PostgreSQL, answers streamed token by token, and an evaluation suite that runs in CI so a change to the prompt or the search cannot quietly make answers worse.

![Laboral CO answering a severance question, citing the articles it used and opening one](docs/img/demo.gif)

Live demo: **https://laboral.157-137-213-33.sslip.io** (answers by Gemini's free tier, with per-IP and daily token limits).

## Highlights

| Area | What it does | How |
| --- | --- | --- |
| **Corpus** | The official text, kept current | A [parser](backend/laboral/corpus/parser.py) for the Senate's consolidated pages: all 492 CST articles plus Ley 2466 de 2025, each with its Parte > Título > Capítulo path, repeal status and "notas de vigencia". A [monthly workflow](.github/workflows/corpus.yml) downloads the pages, archives them and opens a pull request with the rebuilt JSON snapshot, so new law text is reviewed before the demo uses it and ingestion never needs the network |
| **Search** | Finds the right article for how people actually ask | Article-level chunks with Spanish embeddings (`jina-embeddings-v2-base-es`) in pgvector (HNSW), plus exact matching when the question names an article. Spanish full-text search and RRF fusion are implemented and evaluated too; the default was chosen by the numbers below |
| **Agent** | Looks things up before it answers | A [tool loop](backend/laboral/agent.py) with six tools: search the law, read an article, compute final pay, compute severance, count business days with Colombian holidays, look up the minimum wage of any year |
| **Citation check** | No invented articles | The agent may only cite articles its tools returned during that answer; anything else is stripped from the sources and shown struck through in the UI |
| **Calculators** | Exact pesos | [Cesantías, interest, prima, vacations and art. 64 severance](backend/laboral/tools/calculators.py) on the 360-day commercial year, with the transport allowance rule, the Ley 50 de 1990 table for contracts older than 1993 and [minimum wages from 2020 to 2027](backend/data/wages.yaml); each line carries its formula and legal basis |
| **Streaming** | Answers appear as they are written | Server-sent events carry tokens, tool calls, tool results and verified citations; the UI renders calculations as a payslip while the model is still writing |
| **Providers** | Swap the model with one variable | Adapters for the Anthropic and Google SDKs behind one interface, with the provider's raw turns stored so conversations replay exactly; a no-model mode returns the most relevant articles when no key is configured or the daily budget is spent |
| **Evaluation** | Quality you can measure | Retrieval metrics (recall@k, MRR, nDCG) per search strategy on 61 labelled questions, and an agent evaluation for citation recall, tool choice, exact amounts, refusals and LLM-judged faithfulness |
| **Cost control** | Safe to leave public | Per-IP limits in nginx and the API, a cap on answers in flight, a daily token budget that reserves tokens before each answer and still counts cancelled ones, prompt caching, per-question cost and latency traces |
| **Privacy** | Questions are not public | Each browser sees only the traces of its own questions; the full list needs an admin token that never leaves the server, and questions are deleted after 30 days |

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

[The dataset](backend/data/eval/dataset.yaml) has 61 questions written the way people ask them ("me despidieron sin justa causa tras 3 años..."), each labelled with the articles a correct answer must rest on, plus calculation cases with amounts worked out by hand and out-of-scope prompts the agent should decline.

**Retrieval** on the 56 questions with a labelled article, 550 articles in the index ([report](backend/data/eval/retrieval.json)):

| Strategy | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 latency |
| --- | --- | --- | --- | --- | --- | --- |
| Vectors | 0.62 | 0.87 | 0.90 | 0.72 | 0.77 | 44 ms |
| Spanish full text | 0.20 | 0.46 | 0.55 | 0.31 | 0.37 | 12 ms |
| Vectors + full text + exact article (RRF) | 0.55 | 0.87 | 0.90 | 0.69 | 0.74 | 55 ms |
| **Vectors + exact article (default)** | **0.66** | **0.88** | **0.90** | **0.75** | **0.79** | 45 ms |

What the numbers changed along the way:

- The first run used `paraphrase-multilingual-MiniLM-L12-v2` and equal-weight fusion: hybrid recall@5 was **0.64**. Switching to a Spanish embedding model took vectors from 0.73 to 0.87.
- Full-text search matches the stop-word-heavy way people ask ("¿cuántos días me tocan...?") poorly, and in an equal fusion it pushed correct vector hits down. Reducing its weight recovered recall@5 but still cost recall@1, so the agent searches with vectors plus the exact-article signal, and full text stays in the evaluation as a baseline.
- Fixing the parser (seven CST articles were glued to their neighbours, and article 65 mixed its old and new wording) raised recall@1 from 0.63 to 0.66.
- Ley 2466 de 2025 repeats the text of the CST articles it rewrites; those 19 articles are dropped at build time because the consolidated CST already contains them.

CI runs this evaluation against the real corpus and embedding model on every push and fails the build if recall@5 of the default strategy falls below 0.85. `laboral eval agent` scores answers end to end (citation recall, tool choice, exact amounts, refusals, LLM-judged faithfulness); it calls a paid or rate-limited model, so it runs on demand rather than in CI.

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

## Configuration

Every setting is an environment variable listed with its default in [.env.example](.env.example). The wage table lives in [backend/data/wages.yaml](backend/data/wages.yaml): add each year when its decree is issued (a test fails on 1 January if the new year is missing). Design decisions are recorded in [docs/adr](docs/adr), changes in [CHANGELOG.md](CHANGELOG.md), and how to contribute in [CONTRIBUTING.md](CONTRIBUTING.md).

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

## Limitations

- **Not legal advice.** Answers are general information; a real case depends on facts, collective agreements and case law the agent does not see.
- **Only the CST and Ley 2466 de 2025.** Decrees, collective agreements, Ley 50 de 1990 and Ley 52 de 1975 are not in the corpus (the Senate does not publish the last two as consolidated pages); the calculators apply them by formula.
- **Court rulings appear only as the notes the Senate attaches** to each article ("notas de vigencia"); the agent does not read the judgments.
- **Calculations assume** continuous service with one employer, a fixed monthly salary and no unpaid leave. 2027 minimum wage figures are provisional until the decrees are issued.
- **The demo uses Gemini's free tier**, so answers can slow down or fall back to the no-model mode when the daily budget or the free quota runs out.

## Data source

The law text comes from the consolidated pages published by the Secretaría General del Senado de la República. Ley 52 de 1975 (interest on cesantías) is not published there, so the calculators name it in the formula instead of citing it as an article.

## Disclaimer

This is a portfolio project. Its answers are general information based on the published law and do not replace advice from a lawyer.

## Author

Samuel David Molina Romero · [GitHub](https://github.com/TheOnemoxh)
