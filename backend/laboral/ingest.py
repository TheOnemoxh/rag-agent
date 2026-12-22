"""Load the corpus snapshot into PostgreSQL: articles, chunks and embeddings.

Ingestion is idempotent. Every chunk stores a hash of what was embedded (text plus
embedding model), so a re-run only embeds chunks whose text or model changed.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from laboral.corpus.fetch import load_corpus
from laboral.corpus.schema import CorpusDocument, ParsedArticle
from laboral.embeddings import Embedder
from laboral.models import Article, Chunk, Document

MAX_CHUNK_CHARS = 1600
TARGET_CHUNK_CHARS = 1000
_PARAGRAPH_MARK = re.compile(r"(?=PAR[AÁ]GRAFO|\n)", re.IGNORECASE)


@dataclass(frozen=True)
class ChunkDraft:
    ordinal: int
    text: str
    embed_text: str
    search_text: str


def split_article(text: str) -> list[str]:
    """Whole article if it is short; otherwise paragraph groups of about 1000 chars."""
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]
    pieces = [p.strip() for p in _PARAGRAPH_MARK.split(text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) > TARGET_CHUNK_CHARS:
            chunks.append(current)
            current = piece
        else:
            current = f"{current}\n{piece}".strip()
    if current:
        chunks.append(current)
    # A single giant paragraph still has to fit the embedding model's window.
    result: list[str] = []
    for chunk in chunks:
        while len(chunk) > MAX_CHUNK_CHARS:
            cut = chunk.rfind(". ", 0, TARGET_CHUNK_CHARS) + 1 or TARGET_CHUNK_CHARS
            result.append(chunk[:cut].strip())
            chunk = chunk[cut:].strip()
        if chunk:
            result.append(chunk)
    return result


def chunk_article(document: CorpusDocument, article: ParsedArticle) -> list[ChunkDraft]:
    heading = f"{document.title}. Artículo {article.number}. {article.title}."
    return [
        ChunkDraft(
            ordinal=index,
            text=piece,
            embed_text=f"{heading}\n{piece}",
            search_text=f"{article.title}. {piece}",
        )
        for index, piece in enumerate(split_article(article.text))
    ]


def content_hash(embedder: Embedder, text: str) -> str:
    return hashlib.sha256(f"{embedder.name}\x00{text}".encode()).hexdigest()


@dataclass
class IngestReport:
    documents: int = 0
    articles: int = 0
    chunks_embedded: int = 0
    chunks_unchanged: int = 0
    articles_removed: int = 0


async def ingest_document(
    session: AsyncSession, document: CorpusDocument, embedder: Embedder, report: IngestReport
) -> None:
    db_document = await session.scalar(select(Document).where(Document.code == document.code))
    if db_document is None:
        db_document = Document(code=document.code, title="", source_url="")
        session.add(db_document)
    db_document.title = document.title
    db_document.source_url = document.source_url
    db_document.retrieved_on = document.retrieved_on
    await session.flush()

    existing = {
        a.label: a
        for a in await session.scalars(
            select(Article)
            .where(Article.document_id == db_document.id)
            .options(selectinload(Article.chunks))
        )
    }
    wanted: set[str] = set()
    for position, parsed in enumerate(document.articles):
        label = document.label(parsed)
        wanted.add(label)
        article = existing.get(label)
        if article is None:
            article = Article(document_id=db_document.id, label=label, chunks=[])
            session.add(article)
        article.number = parsed.number
        article.title = parsed.title[:500]
        article.path = " > ".join(parsed.path)[:600]
        article.text = parsed.text
        article.notes = parsed.notes
        article.status = parsed.status
        article.url = parsed.url
        article.position = position
        report.articles += 1

        drafts = chunk_article(document, parsed)
        hashes = [content_hash(embedder, d.embed_text) for d in drafts]
        if [c.content_hash for c in article.chunks] == hashes:
            report.chunks_unchanged += len(drafts)
            continue
        vectors = await embedder.embed_documents([d.embed_text for d in drafts])
        article.chunks = [
            Chunk(
                ordinal=d.ordinal,
                text=d.text,
                search_text=d.search_text,
                content_hash=h,
                embedding_model=embedder.name,
                embedding=v,
            )
            for d, h, v in zip(drafts, hashes, vectors, strict=True)
        ]
        report.chunks_embedded += len(drafts)

    stale = set(existing) - wanted
    if stale:
        await session.execute(delete(Article).where(Article.label.in_(stale)))
        report.articles_removed += len(stale)
    report.documents += 1


async def ingest_corpus(
    session: AsyncSession, corpus_dir: Path, embedder: Embedder
) -> IngestReport:
    report = IngestReport()
    for document in load_corpus(corpus_dir):
        await ingest_document(session, document, embedder, report)
        await session.commit()
    return report
