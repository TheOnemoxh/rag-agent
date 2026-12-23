"""Turn the Senado's HTML pages of a law into structured articles.

The official pages are long documents where the structure only lives in the
text: ``LIBRO PRIMERO``, ``TITULO II``, ``CAPITULO I`` headings, then
``ARTICULO 64. TITLE. text...`` paragraphs. Editorial material sits between
articles (``Notas de Vigencia``, ``Jurisprudencia``, ``Legislación Anterior``):
we keep the short validity notes, because they say what modified or repealed
an article, and drop the rest, because old wording must never be cited as law.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from selectolax.lexbor import LexborHTMLParser as HTMLParser

from laboral.corpus.schema import ParsedArticle

BLOCK_TAGS = "p, h1, h2, h3, h4, h5, h6, li, td"

# The Senate's pages sometimes split the word ("A RTÍCULO 40", "ART ICULO 266") or use the
# plural ("ARTICULOS 438").
_ARTICLE = re.compile(
    r"^A\s?RT\s?[IÍ]\s?CULOS?\s+(?P<num>\d+(?:\s*[oº°])?(?:[-\s]?[A-Z](?![a-zA-Z]))?)\s*[.:-]?\s*(?P<rest>.*)$",
    re.IGNORECASE,
)
_LEVELS = ("PARTE", "LIBRO", "TITULO", "CAPITULO")
_HEADING = re.compile(
    r"^(?P<level>PARTE|LIBRO|T[IÍ]TULO|CAP[IÍ]TULO)\s+(?P<ord>[A-ZÁÉÍÓÚ0-9]+)\b\.?\s*(?P<name>.*)$"
)
# The Código writes its parts the other way round: "PRIMERA PARTE. DERECHO INDIVIDUAL...".
_PART = re.compile(
    r"^(?P<ord>PRIMERA|SEGUNDA|TERCERA|CUARTA|QUINTA)\s+(?P<level>PARTE)\b\.?\s*(?P<name>.*)$"
)
# Editorial sections: everything under them until the next article is dropped.
_EDITORIAL = (
    "notas de vigencia",
    "notas del editor",
    "notas de la relatoria",
    "jurisprudencia vigencia",
    "jurisprudencia concordante",
    "jurisprudencia",
    "legislacion anterior",
    "concordancias",
    "doctrina concordante",
    "texto original",
    "texto modificado",
)
_KEEP_NOTES_UNDER = ("notas de vigencia",)
# Navigation and the copyright notice repeated at the end of every page of the compilation.
_PAGE_CHROME = re.compile(
    r"^(?:anterior\s*\|\s*siguiente|las notas de vigencia, concordancias, notas del editor, forma)"
)
_INLINE_NOTE = re.compile(r"<\s*([^<>]{8,400})\s*>")
_REPEALED = re.compile(r"derogad[oa]", re.IGNORECASE)
_ROMAN = re.compile(r"^[ivxlc]+\.?$", re.IGNORECASE)


# The Código's headings and titles are in capitals without accents. These words and endings
# always carry one in Spanish, so they can be restored safely.
_ACCENTED = {
    "titulo": "título",
    "capitulo": "capítulo",
    "articulo": "artículo",
    "articulos": "artículos",
    "codigo": "código",
    "publico": "público",
    "publicos": "públicos",
    "publica": "pública",
    "publicas": "públicas",
    "minimo": "mínimo",
    "maximo": "máximo",
    "dias": "días",
    "dia": "día",
    "medica": "médica",
    "medico": "médico",
    "economica": "económica",
    "economicas": "económicas",
    "tecnico": "técnico",
    "regimen": "régimen",
    "jubilacion": "jubilación",
    "pension": "pensión",
    "domesticos": "domésticos",
    "transito": "tránsito",
    "huerfanos": "huérfanos",
}
_ACCENT_SUFFIX = re.compile(r"(?<=[a-zñ])([cs])ion\b")


def restore_accents(text: str) -> str:
    """ "Prohibicion de huelga en los servicios publicos" -> "Prohibición ... públicos"."""

    def word(match: re.Match[str]) -> str:
        w = match.group(0)
        fixed = _ACCENTED.get(w.lower())
        if fixed is None:
            return w
        return fixed.capitalize() if w[:1].isupper() else fixed

    return _ACCENT_SUFFIX.sub(r"\1ión", re.sub(r"[A-Za-zñÑ]+", word, text))


def heading_case(text: str) -> str:
    """ "CAPITULO VI. TERMINACION DEL CONTRATO" -> "Capítulo VI. Terminación del contrato"."""
    words = normalize_space(text).lower().split(" ")
    words = [w.upper() if _ROMAN.match(w) and len(w) <= 6 else w for w in words]
    sentences = " ".join(words).split(". ")
    return restore_accents(". ".join(part[:1].upper() + part[1:] for part in sentences))


def title_case(title: str) -> str:
    """An article title in capitals becomes a sentence, accents restored."""
    title = _BRACED.sub(r"\1", title)
    if not title.isupper():
        return title
    return restore_accents(title.capitalize())


_MAX_NOTE = 300
_BRACED = re.compile(r"\{([^{}]{1,60})\}")


def fold(text: str) -> str:
    """Lowercase and strip accents, for matching headings written either way."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower().strip()


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def normalize_number(raw: str) -> str:
    """``1o`` -> ``1``, ``161 A`` -> ``161A``, ``64`` -> ``64``."""
    cleaned = re.sub(r"\s*[oº°]$", "", raw.strip(), flags=re.IGNORECASE)
    return re.sub(r"[-\s]", "", cleaned).upper()


def html_blocks(html: str) -> list[str]:
    """The text of every paragraph-like element, in document order."""
    tree = HTMLParser(html)
    for junk in tree.css("script, style, noscript, nav, header, footer"):
        junk.decompose()
    blocks: list[str] = []
    root = tree.body or tree.root
    if root is None:
        return blocks
    for node in root.css(BLOCK_TAGS):
        # A container whose text is repeated by nested block elements is skipped.
        if any(child.mem_id != node.mem_id for child in node.css(BLOCK_TAGS)):
            continue
        text = normalize_space(node.text(separator=" "))
        if text:
            blocks.append(text)
    return blocks


@dataclass
class _Draft:
    number: str
    title: str
    path: list[str]
    url: str
    lines: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    repealed: bool = False
    # Inside a "<Texto original ...>" passage: superseded wording, kept out of the text.
    in_original: bool = False


def _split_title(rest: str) -> tuple[str, str]:
    """``TITLE IN CAPS. Body text`` -> (``Title in caps``, ``Body text``)."""
    rest = rest.strip()
    # Leading inline note such as "<Artículo modificado por ...>" belongs to the body.
    match = re.match(r"^(?P<title>[^<]*?[A-ZÁÉÍÓÚÑ][^a-záéíóúñ<]{2,}?)\.\s+(?P<body>.*)$", rest)
    if match and match.group("title").upper() == match.group("title"):
        return match.group("title").strip(" ."), match.group("body").strip()
    if rest.isupper():
        return rest.strip(" ."), ""
    return "", rest


def _add_line(text: str, draft: _Draft) -> None:
    """Add one paragraph to the article, skipping superseded wording and repeats.

    The Senate shows an amended paragraph twice: first the original wording under a
    ``<Texto original ...>`` note, then ``<... El nuevo texto es el siguiente:>`` and the
    wording in force. Only the latter is law today.
    """
    notes = [fold(n) for n in _INLINE_NOTE.findall(text)]
    if any(n.startswith("texto original") for n in notes):
        draft.in_original = True
    if any("nuevo texto es el siguiente" in n for n in notes):
        draft.in_original = False
    line = _clean_body(text, draft)
    if draft.in_original or not line:
        return
    if draft.lines and draft.lines[-1] == line:  # same literal printed twice in a row
        return
    draft.lines.append(line)


def _clean_body(text: str, draft: _Draft) -> str:
    """Pull ``<...>`` editorial notes out of the article text."""

    def _note(match: re.Match[str]) -> str:
        note = normalize_space(match.group(1))
        if note and note not in draft.notes:
            draft.notes.append(note[:_MAX_NOTE])
        if _REPEALED.search(note) and re.search(r"art[ií]culo", note, re.IGNORECASE):
            draft.repealed = draft.repealed or not draft.lines
        return " "

    # The Senate marks words replaced by court rulings with braces: "Todo {empleador} esta".
    return normalize_space(_BRACED.sub(r"\1", _INLINE_NOTE.sub(_note, text)))


def parse_blocks(blocks: list[str], *, base_url: str) -> list[ParsedArticle]:
    path: dict[str, str] = {}
    articles: list[ParsedArticle] = []
    draft: _Draft | None = None
    editorial: str | None = None
    pending_heading: str | None = None

    def flush() -> None:
        nonlocal draft
        if draft is None:
            return
        body = "\n".join(line for line in draft.lines if line)
        repealed = draft.repealed or bool(_REPEALED.search(draft.title))
        title = draft.title or ("Derogado" if repealed else body.split(".")[0][:80])
        if not body and repealed:
            body = "Artículo derogado."
        elif not body and draft.notes:
            # Only an editor's note is left, e.g. "subrogado por el art. 7 del Decreto 2351 de
            # 1965. Ver artículo 62": the text now lives elsewhere, so the article is not in force.
            body, repealed = f"Sin texto vigente. {draft.notes[0]}", True
        if body:
            articles.append(
                ParsedArticle(
                    number=draft.number,
                    title=title_case(title),
                    path=list(draft.path),
                    text=body,
                    notes=draft.notes,
                    status="derogado" if repealed else "vigente",
                    url=f"{draft.url}#{draft.number}",
                )
            )
        draft = None

    for block in blocks:
        folded = fold(block)
        if _PAGE_CHROME.match(folded):
            continue

        heading = (
            _HEADING.match(block) or _PART.match(block)
            if block.isupper() or block[:8].isupper()
            else None
        )
        if heading:
            flush()
            editorial = None
            level = fold(heading.group("level")).upper()
            name = normalize_space(heading.group("name"))
            words = (heading.group("level"), heading.group("ord"))
            label = heading_case(" ".join(reversed(words) if heading.re is _PART else words))
            path[level] = heading_case(f"{label}. {name}") if name else label
            for deeper in _LEVELS[_LEVELS.index(level) + 1 :]:
                path.pop(deeper, None)
            pending_heading = None if name else level
            continue

        if pending_heading and block.isupper() and len(block) < 160:
            path[pending_heading] = heading_case(f"{path[pending_heading]}. {block}")
            pending_heading = None
            continue
        pending_heading = None

        article = _ARTICLE.match(block)
        if article:
            flush()
            editorial = None
            title, body = _split_title(article.group("rest"))
            draft = _Draft(
                number=normalize_number(article.group("num")),
                title=title,
                path=[path[level] for level in _LEVELS if level in path],
                url=base_url,
            )
            if body:
                _add_line(body, draft)
            continue

        if draft is None:
            continue

        section = next((name for name in _EDITORIAL if folded.startswith(name)), None)
        if section and len(folded) < len(section) + 40:
            editorial = section
            continue

        if editorial is not None:
            if editorial in _KEEP_NOTES_UNDER and len(draft.notes) < 6:
                note = normalize_space(block.strip("- "))[:_MAX_NOTE]
                if note and note not in draft.notes:
                    draft.notes.append(note)
            continue

        _add_line(block, draft)

    flush()
    return _dedupe(articles)


def _dedupe(articles: list[ParsedArticle]) -> list[ParsedArticle]:
    """Keep the first occurrence of each number (tables of contents repeat them)."""
    seen: dict[str, int] = {}
    result: list[ParsedArticle] = []
    for article in articles:
        if article.number in seen:
            kept = result[seen[article.number]]
            if len(article.text) > len(kept.text) and kept.text == "Artículo derogado.":
                result[seen[article.number]] = article
            continue
        seen[article.number] = len(result)
        result.append(article)
    return result


def parse_html(pages: list[str], *, base_url: str) -> list[ParsedArticle]:
    blocks: list[str] = []
    for page in pages:
        blocks.extend(html_blocks(page))
    return parse_blocks(blocks, base_url=base_url)
