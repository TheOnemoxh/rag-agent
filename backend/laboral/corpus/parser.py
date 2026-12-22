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

_ARTICLE = re.compile(
    r"^ART[IÍ]CULO\s+(?P<num>\d+(?:\s*[oº°])?(?:[-\s]?[A-Z](?![a-zA-Z]))?)\s*[.:-]?\s*(?P<rest>.*)$",
    re.IGNORECASE,
)
_LEVELS = ("PARTE", "LIBRO", "TITULO", "CAPITULO")
_HEADING = re.compile(
    r"^(?P<level>PARTE|LIBRO|T[IÍ]TULO|CAP[IÍ]TULO)\s+(?P<ord>[A-ZÁÉÍÓÚ0-9]+)\b\.?\s*(?P<name>.*)$"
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
_INLINE_NOTE = re.compile(r"<\s*([^<>]{8,400})\s*>")
_REPEALED = re.compile(r"derogad[oa]", re.IGNORECASE)
_ROMAN = re.compile(r"^[ivxlc]+\.?$", re.IGNORECASE)


def heading_case(text: str) -> str:
    """ "CAPITULO VI. TERMINACION DEL CONTRATO" -> "Capitulo VI. Terminacion del contrato"."""
    words = normalize_space(text).lower().split(" ")
    words = [w.upper() if _ROMAN.match(w) and len(w) <= 6 else w for w in words]
    sentences = " ".join(words).split(". ")
    return ". ".join(part[:1].upper() + part[1:] for part in sentences)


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
                    title=title.capitalize() if title.isupper() else title,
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

        heading = _HEADING.match(block) if block.isupper() or block[:8].isupper() else None
        if heading:
            flush()
            editorial = None
            level = fold(heading.group("level")).upper()
            name = normalize_space(heading.group("name"))
            label = heading_case(f"{heading.group('level')} {heading.group('ord')}")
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
                draft.lines.append(_clean_body(body, draft))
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

        draft.lines.append(_clean_body(block, draft))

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
