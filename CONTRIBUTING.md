# Contributing

## Setup
```bash
cd backend && uv sync --extra local-embeddings && cd ../frontend && npm install
pip install pre-commit && pre-commit install   # ruff, oxlint and basic checks on commit
```
The backend tests need PostgreSQL with pgvector and a database whose name ends in `_test` (the suite drops its schema): `TEST_DATABASE_URL=postgresql+asyncpg://laboral:laboral@localhost:5432/laboral_test`.

## Before opening a pull request
- `uv run ruff check . && uv run ruff format --check . && uv run mypy laboral && uv run pytest --cov=laboral` in `backend/`
- `npm run lint && npm run typecheck && npm test` in `frontend/`
- A schema change needs an Alembic migration; CI runs `alembic check`.
- A parser change needs `laboral corpus build` against the archived pages (`git fetch origin refs/snapshots/corpus-raw`) and the rebuilt `data/corpus/*.json` in the same pull request; `tests/test_corpus_snapshot.py` checks it.

## Every January
Add the new year to `backend/data/wages.yaml` once the minimum wage decree is issued. `test_wage_table_covers_the_current_year` fails until then.

## Commits
Short imperative subject; the body says why. Never commit `.env` or keys: the model key is set as an environment variable or a repository secret.
