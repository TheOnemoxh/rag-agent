"""The corpus snapshot format: what the parser writes and ingestion reads."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class SourceSpec(BaseModel):
    """One law to download, as listed in ``sources.yaml``."""

    code: str = Field(pattern=r"^[A-Z0-9_]+$")  # used in citation labels: CST-64
    title: str
    url: str
    follow_pages: bool = False  # the Senado splits long codes into _prNNN pages
    # Articles that only rewrite a CST article ("Modifíquese el artículo 161 del Código
    # Sustantivo del Trabajo...") duplicate the consolidated CST text, so they are left out.
    drop_cst_amendments: bool = False


class ParsedArticle(BaseModel):
    number: str
    title: str
    path: list[str]
    text: str
    notes: list[str] = []
    status: Literal["vigente", "derogado"] = "vigente"
    url: str


class CorpusDocument(BaseModel):
    code: str
    title: str
    source_url: str
    retrieved_on: date | None = None
    articles: list[ParsedArticle]

    def label(self, article: ParsedArticle) -> str:
        return f"{self.code}-{article.number}"
