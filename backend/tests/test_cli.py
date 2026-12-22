import json
from pathlib import Path

import httpx
import pytest
import respx

from laboral import cli
from laboral.config import get_settings
from laboral.corpus import fetch

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def corpus_env(tmp_path, monkeypatch):
    monkeypatch.setenv("LABORAL_CORPUS_DIR", str(tmp_path / "corpus"))
    get_settings.cache_clear()
    yield tmp_path / "corpus"
    get_settings.cache_clear()


@pytest.fixture
def only_fixture_sources(monkeypatch):
    from tests.conftest import SPECS

    monkeypatch.setattr(fetch, "load_sources", lambda path=None: SPECS)


def test_corpus_build(corpus_env, only_fixture_sources, capsys):
    assert cli.main(["corpus", "build", "--raw-dir", str(FIXTURES / "raw")]) == 0
    assert json.loads(capsys.readouterr().out) == {"articles": {"CST": 11, "L52_1975": 2}}
    document = json.loads((corpus_env / "CST.json").read_text("utf-8"))
    assert document["source_url"].startswith("https://")
    assert document["articles"][0]["number"] == "22"


def test_corpus_build_without_downloads(corpus_env, only_fixture_sources, tmp_path):
    with pytest.raises(FileNotFoundError):
        cli.main(["corpus", "build", "--raw-dir", str(tmp_path / "empty")])


@respx.mock
def test_corpus_fetch_follows_pages(tmp_path, monkeypatch, capsys):
    from laboral.corpus.schema import SourceSpec

    base = "https://senado.test/basedoc/codigo.html"
    monkeypatch.setattr(
        fetch,
        "load_sources",
        lambda path=None: [SourceSpec(code="CST", title="t", url=base, follow_pages=True)],
    )
    respx.get(base).mock(
        return_value=httpx.Response(
            200,
            content='<a href="codigo_pr001.html">1</a> índice'.encode("latin-1"),
            headers={"content-type": "text/html; charset=ISO-8859-1"},
        )
    )
    respx.get("https://senado.test/basedoc/codigo_pr001.html").mock(
        return_value=httpx.Response(
            200,
            content='página <a href="codigo_pr002.html">2</a> <a href="codigo.html#1">i</a>'.encode(
                "windows-1252"
            ),
        )
    )
    # Each page only links to the next one; the crawler has to keep following.
    respx.get("https://senado.test/basedoc/codigo_pr002.html").mock(
        return_value=httpx.Response(200, text='fin <a href="codigo_pr001.html">1</a>')
    )
    assert cli.main(["corpus", "fetch", "--raw-dir", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out) == {"pages": {"CST": 3}, "errors": {}}
    assert "índice" in (tmp_path / "CST" / "000.html").read_text("utf-8")
    assert "página" in (tmp_path / "CST" / "001.html").read_text("utf-8")
    assert "fin" in (tmp_path / "CST" / "002.html").read_text("utf-8")


def test_load_sources_file():
    codes = [s.code for s in fetch.load_sources()]
    assert codes[0] == "CST"


def _fresh_engine():
    # The CLI runs its own event loop; pooled connections from the test loop cannot follow.
    from laboral.db import get_engine, get_sessionmaker

    get_engine.cache_clear()
    get_sessionmaker.cache_clear()


def test_ingest_and_eval_commands(database, corpus_dir, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("LABORAL_CORPUS_DIR", str(corpus_dir))
    get_settings.cache_clear()
    _fresh_engine()
    try:
        assert cli.main(["ingest"]) == 0
        assert json.loads(capsys.readouterr().out)["chunks_embedded"] == 0
        output = tmp_path / "r.json"
        args = [
            "eval",
            "retrieval",
            "--dataset",
            str(FIXTURES / "dataset.yaml"),
            "--output",
            str(output),
        ]
        assert cli.main(args) == 0
        assert cli.main([*args, "--min-recall", "1.01"]) == 1
        agent_args = [
            "eval",
            "agent",
            "--dataset",
            str(FIXTURES / "dataset.yaml"),
            "--output",
            str(tmp_path / "a.json"),
            "--limit",
            "1",
        ]
        assert cli.main(agent_args) == 0
        assert cli.main(["ask", "¿Qué dice el artículo 64?"]) == 0
        assert "CST-64" in capsys.readouterr().out
    finally:
        get_settings.cache_clear()
        _fresh_engine()


def test_api_command_starts_uvicorn(monkeypatch):
    calls = {}
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: calls.update(args=a, kwargs=k))
    assert cli.main(["api", "--port", "9000"]) == 0
    assert calls["args"] == ("laboral.api.app:create_app",)
    assert calls["kwargs"]["factory"] is True and calls["kwargs"]["port"] == 9000
