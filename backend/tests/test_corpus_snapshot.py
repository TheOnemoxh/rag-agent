"""Invariants of the committed corpus: a parser change that breaks them fails here, not in
an answer that cites the wrong text."""

import itertools
import json
import re
from pathlib import Path

import pytest

CORPUS = Path(__file__).resolve().parents[1] / "data" / "corpus"
ARTICLE_START = re.compile(r"(?m)^A?\s?RT\s?[IÍ]\s?CULOS?\s+\d+", re.IGNORECASE)


def load(code: str) -> list[dict]:
    return json.loads((CORPUS / f"{code}.json").read_text("utf-8"))["articles"]


@pytest.fixture(scope="module", params=["CST", "L2466_2025"])
def articles(request):
    return load(request.param)


def test_cst_has_every_article_from_1_to_492():
    numbers = {int(re.match(r"\d+", a["number"]).group()) for a in load("CST")}
    assert numbers == set(range(1, 493))


def test_numbers_are_unique(articles):
    numbers = [a["number"] for a in articles]
    assert len(numbers) == len(set(numbers))


def test_no_article_swallows_another_or_page_chrome(articles):
    for a in articles:
        assert not ARTICLE_START.search(a["text"]), a["number"]
        assert "Anterior | Siguiente" not in a["text"], a["number"]
        assert "derechos de autor" not in a["text"], a["number"]
        assert not re.search(r"(?m)^(PRIMERA|SEGUNDA|TERCERA) PARTE", a["text"]), a["number"]


def test_texts_and_titles_are_clean(articles):
    for a in articles:
        assert a["text"].strip(), a["number"]
        assert "{" not in a["text"] and "{" not in a["title"], a["number"]
        assert not (a["title"].isupper() and len(a["title"]) > 3), a["number"]
        lines = a["text"].split("\n")
        assert all(x != y for x, y in itertools.pairwise(lines)), a["number"]
        assert a["status"] in {"vigente", "derogado"}
        assert a["url"].startswith("https://www.secretariasenado.gov.co/"), a["number"]


def test_amended_article_keeps_only_the_wording_in_force():
    [art65] = [a for a in load("CST") if a["number"] == "65"]
    assert art65["text"].count("Si a la terminación del contrato") == 1
    assert "veinticuatro (24) meses" in art65["text"]
