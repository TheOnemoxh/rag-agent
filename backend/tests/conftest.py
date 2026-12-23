import os

os.environ.update(
    LABORAL_ENVIRONMENT="test",
    LABORAL_DATABASE_URL=os.environ.get(
        "TEST_DATABASE_URL", "postgresql+asyncpg://laboral:laboral@localhost:5432/laboral_test"
    ),
    LABORAL_EMBEDDING_PROVIDER="hashing",
    LABORAL_LLM_PROVIDER="offline",
)

from datetime import date
from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import text

from alembic import command
from laboral.config import get_settings
from laboral.corpus.fetch import build_document
from laboral.corpus.schema import SourceSpec
from laboral.db import get_engine, get_sessionmaker
from laboral.embeddings import HashingEmbedder

BACKEND = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"

SPECS = [
    SourceSpec(
        code="CST",
        title="Código Sustantivo del Trabajo",
        url="https://www.secretariasenado.gov.co/senado/basedoc/codigo_sustantivo_trabajo.html",
        follow_pages=True,
    ),
    SourceSpec(
        code="L52_1975",
        title="Ley 52 de 1975",
        url="https://www.secretariasenado.gov.co/senado/basedoc/ley_0052_1975.html",
    ),
]


@pytest.fixture(scope="session")
def embedder() -> HashingEmbedder:
    return HashingEmbedder(get_settings().embedding_dim)


@pytest.fixture(scope="session")
def corpus_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("corpus")
    for spec in SPECS:
        document = build_document(spec, FIXTURES / "raw", date(2026, 12, 1))
        (out / f"{spec.code}.json").write_text(document.model_dump_json(), "utf-8")
    return out


async def _reset_schema() -> None:
    database = get_engine().url.database or ""
    # The tests drop the whole schema: refuse anything that is not a throwaway test database.
    if not database.endswith("_test"):
        raise RuntimeError(f"refusing to wipe {database!r}: test databases must end in _test")
    async with get_engine().begin() as conn:
        await conn.execute(text("DROP SCHEMA public CASCADE"))
        await conn.execute(text("CREATE SCHEMA public"))
    await get_engine().dispose()


@pytest.fixture(scope="session")
async def database(corpus_dir: Path, embedder: HashingEmbedder) -> None:
    await _reset_schema()
    config = Config(str(BACKEND / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND / "alembic"))
    import asyncio

    await asyncio.to_thread(command.upgrade, config, "head")
    from laboral.ingest import ingest_corpus

    async with get_sessionmaker()() as session:
        await ingest_corpus(session, corpus_dir, embedder)


@pytest.fixture
async def session(database: None):
    async with get_sessionmaker()() as session:
        yield session
