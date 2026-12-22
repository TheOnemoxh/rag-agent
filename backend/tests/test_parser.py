from pathlib import Path

import pytest

from laboral.corpus.fetch import page_links
from laboral.corpus.parser import fold, html_blocks, normalize_number, parse_html

RAW = Path(__file__).parent / "fixtures" / "raw"


@pytest.fixture(scope="module")
def articles():
    pages = [p.read_text("utf-8") for p in sorted((RAW / "CST").glob("*.html"))]
    return {a.number: a for a in parse_html(pages, base_url="https://example.test/cst.html")}


def test_parses_every_article_in_order(articles):
    assert list(articles) == [
        "22",
        "23",
        "64",
        "65",
        "99",
        "186",
        "189",
        "249",
        "253",
        "306",
        "161A",
    ]


def test_title_path_and_url(articles):
    article = articles["64"]
    assert article.title == "Terminacion unilateral del contrato sin justa causa"
    assert article.path[-1] == "Capitulo VI. Terminacion del contrato de trabajo"
    assert article.path[0] == "Parte primera. Derecho individual del trabajo"
    assert article.url == "https://example.test/cst.html#64"


def test_multi_paragraph_body_is_kept(articles):
    text = articles["64"].text
    assert text.startswith("En todo contrato de trabajo")
    assert "treinta (30) días de salario" in text
    assert "PARAGRAFO TRANSITORIO" in text


def test_editorial_notes_are_separated_and_old_text_dropped(articles):
    article = articles["23"]
    assert "Artículo modificado por el artículo 1 de la Ley 50 de 1990" in article.notes[0]
    assert "<" not in article.text
    assert "TEXTO ANTIGUO" not in article.text
    assert any("Diario Oficial" in note for note in article.notes)


def test_repealed_article(articles):
    assert articles["99"].status == "derogado"
    assert articles["99"].title == "Derogado"
    assert articles["64"].status == "vigente"


def test_headings_reset_deeper_levels(articles):
    assert articles["186"].path[1] == "Titulo VII. Descansos obligatorios"
    assert articles["249"].path[1] == "Titulo VIII. Prestaciones patronales comunes"


def test_navigation_is_ignored():
    blocks = html_blocks((RAW / "CST" / "000.html").read_text("utf-8"))
    assert not any("Menu link" in b for b in blocks)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("1o", "1"), ("64", "64"), ("161 A", "161A"), ("161-A", "161A"), ("2º", "2")],
)
def test_normalize_number(raw, expected):
    assert normalize_number(raw) == expected


def test_fold():
    assert fold("  Legislación Anterior ") == "legislacion anterior"


def test_page_links():
    html = '<a href="codigo_sustantivo_trabajo_pr002.html">2</a><a href="codigo_sustantivo_trabajo_pr001.html">1</a><a href="otro.html">x</a>'
    base = "https://www.secretariasenado.gov.co/senado/basedoc/codigo_sustantivo_trabajo.html"
    assert page_links(html, base) == [
        "https://www.secretariasenado.gov.co/senado/basedoc/codigo_sustantivo_trabajo_pr001.html",
        "https://www.secretariasenado.gov.co/senado/basedoc/codigo_sustantivo_trabajo_pr002.html",
    ]


def test_empty_html():
    assert parse_html(["<html></html>"], base_url="x") == []


def test_fetch_all_keeps_going_when_one_source_fails(tmp_path):
    import httpx
    import respx

    from laboral.corpus.fetch import fetch_all
    from laboral.corpus.schema import SourceSpec

    ok = SourceSpec(code="OK", title="ok", url="https://example.test/ok.html")
    down = SourceSpec(code="DOWN", title="down", url="https://example.test/down.html")
    with respx.mock:
        respx.get(ok.url).mock(return_value=httpx.Response(200, text="<p>hola</p>"))
        respx.get(down.url).mock(side_effect=httpx.ConnectError("reset"))
        counts, errors = fetch_all(tmp_path, [down, ok])
    assert counts == {"OK": 1}
    assert "ConnectError" in errors["DOWN"]
    assert (tmp_path / "OK" / "000.html").read_text("utf-8").endswith("<p>hola</p>")


def test_article_left_with_only_an_editor_note_is_not_in_force():
    html = (
        "<p>ARTICULO 63. TERMINACION CON PREVIO AVISO. &lt;Artículo subrogado por el Artículo 7o."
        " del Decreto 2351 de 1965. Ver artículo 62&gt;</p><p>ARTICULO 64. OTRO. Texto.</p>"
    )
    articles = {a.number: a for a in parse_html([html], base_url="https://x.test/c.html")}
    assert articles["63"].status == "derogado"
    assert articles["63"].text.startswith("Sin texto vigente. Artículo subrogado")
    assert articles["64"].status == "vigente"


def test_court_replacement_braces_are_removed():
    html = "<p>ARTICULO 249. REGLA GENERAL. Todo {empleador} esta obligado a pagar.</p>"
    [article] = parse_html([html], base_url="https://x.test/c.html")
    assert article.text == "Todo empleador esta obligado a pagar."


def test_amendments_to_the_cst_are_recognised():
    from laboral.corpus.fetch import _CST_AMENDMENT

    assert _CST_AMENDMENT.match(
        'Modifíquese el artículo 161 del Código Sustantivo del Trabajo, el cual quedará así: "'
    )
    assert _CST_AMENDMENT.match("Adiciónese el artículo 81A del Código Sustantivo del Trabajo")
    assert not _CST_AMENDMENT.match("Modifíquese el artículo 22 de la Ley 50 de 1990")
    assert not _CST_AMENDMENT.match("Las empresas de plataformas digitales de reparto deberán")
