"""Hybrid retrieval: vector similarity + Spanish full-text search + exact article lookup.

Each signal returns a ranked list of chunks. Reciprocal Rank Fusion (RRF) merges the
lists without having to calibrate their scores against each other, then chunks are
grouped by article, because the article is the unit the agent cites.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Literal

from sqlalchemy import Select, Text, cast, func, select
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.ext.asyncio import AsyncSession

from laboral.embeddings import Embedder
from laboral.models import Article, Chunk, Document

Strategy = Literal["vector", "fulltext", "hybrid", "vector_exact"]
# Chosen by measurement (see data/eval/retrieval.json): vectors plus the exact article
# match beat every fusion with full text on conversational questions.
DEFAULT_STRATEGY: Strategy = "vector_exact"
CANDIDATES = 30

# "art. 64", "artículo 249", "articulo 161-A", "arts 64 y 65". Every repetition needs a
# separator and the suffix allows at most three spaces or dashes, so matching stays linear
# however long the question (no nested optional parts for the engine to try in many ways).
_SUFFIX = r"(?:[ -]{0,3}[a-d]\b)?"
_ARTICLE_REF = re.compile(
    rf"\bart(?:[íi]culos?|s?\.?)\s*(\d{{1,4}}{_SUFFIX}(?:\s*(?:,|y|e)\s*\d{{1,4}}{_SUFFIX}){{0,20}})",
    re.IGNORECASE,
)
# Suffix letters on CST articles run from A to D ("161-A"); "y" and "e" are conjunctions.
_NUMBER = re.compile(r"(\d{1,4})(?:[ -]{0,3}([a-d])\b)?", re.IGNORECASE)


@dataclass
class Hit:
    label: str
    title: str
    path: str
    status: str
    url: str
    text: str  # best-matching chunk
    score: float
    signals: dict[str, int] = field(default_factory=dict)  # signal -> 1-based rank


def article_refs(query: str) -> list[str]:
    """Article numbers the user named explicitly, normalized like the corpus (161A)."""
    numbers: list[str] = []
    for group in _ARTICLE_REF.findall(query):
        for number, letter in _NUMBER.findall(group):
            numbers.append(f"{number}{letter.upper()}")
    return list(dict.fromkeys(numbers))


def _base_query(include_repealed: bool, codes: list[str] | None) -> Select[int, int]:
    query = select(Chunk.id, Chunk.article_id).join(Article).join(Document)
    if not include_repealed:
        query = query.where(Article.status == "vigente")
    if codes:
        query = query.where(Document.code.in_(codes))
    return query


async def _vector_ranks(
    session: AsyncSession, vector: list[float], include_repealed: bool, codes: list[str] | None
) -> list[int]:
    query = (
        _base_query(include_repealed, codes)
        .order_by(Chunk.embedding.cosine_distance(vector))
        .limit(CANDIDATES)
    )
    return [row.id for row in await session.execute(query)]


async def _fulltext_ranks(
    session: AsyncSession, query_text: str, include_repealed: bool, codes: list[str] | None
) -> list[int]:
    # plainto_tsquery ANDs every word; questions are long, so OR the stems instead
    # and let ts_rank_cd reward chunks that match more of them.
    tsquery = cast(
        func.replace(
            cast(func.plainto_tsquery("spanish", func.immutable_unaccent(query_text)), Text),
            "&",
            "|",
        ),
        TSQUERY,
    )
    rank = func.ts_rank_cd(Chunk.tsv, tsquery, 32)
    query = (
        _base_query(include_repealed, codes)
        .where(Chunk.tsv.op("@@")(tsquery))
        .order_by(rank.desc(), Chunk.id)
        .limit(CANDIDATES)
    )
    return [row.id for row in await session.execute(query)]


async def _exact_ranks(
    session: AsyncSession, query_text: str, include_repealed: bool, codes: list[str] | None
) -> list[int]:
    numbers = article_refs(query_text)
    if not numbers:
        return []
    query = (
        _base_query(include_repealed, codes or ["CST"])
        .where(Article.number.in_(numbers), Chunk.ordinal == 0)
        .order_by(Article.position)
    )
    return [row.id for row in await session.execute(query)]


# An explicit "art. 64" in the question is a near-certain match. Full-text search over
# conversational questions is noisy (measured on the eval set: recall@5 0.41 against 0.87
# for vectors, and equal-weight fusion pulled hybrid down to 0.75), so only its top few
# results count, at a weight that reorders close vector candidates but cannot outvote them.
RRF_WEIGHTS = {"exact": 2.0, "vector": 1.0, "fulltext": 0.15}
FULLTEXT_TOP = 5


def rrf(rankings: dict[str, list[int]], k: int) -> dict[int, tuple[float, dict[str, int]]]:
    fused: dict[int, tuple[float, dict[str, int]]] = {}
    for signal, ids in rankings.items():
        for rank, chunk_id in enumerate(ids, start=1):
            score, signals = fused.get(chunk_id, (0.0, {}))
            weight = RRF_WEIGHTS.get(signal, 1.0)
            fused[chunk_id] = (score + weight / (k + rank), {**signals, signal: rank})
    return fused


async def search(
    session: AsyncSession,
    embedder: Embedder,
    query_text: str,
    *,
    top_k: int = 6,
    strategy: Strategy = DEFAULT_STRATEGY,
    include_repealed: bool = False,
    codes: list[str] | None = None,
    rrf_k: int = 60,
) -> list[Hit]:
    rankings: dict[str, list[int]] = {}
    if strategy in ("vector", "hybrid", "vector_exact"):
        vector = await embedder.embed_query(query_text)
        rankings["vector"] = await _vector_ranks(session, vector, include_repealed, codes)
    if strategy in ("fulltext", "hybrid"):
        ranks = await _fulltext_ranks(session, query_text, include_repealed, codes)
        rankings["fulltext"] = ranks if strategy == "fulltext" else ranks[:FULLTEXT_TOP]
    if strategy in ("hybrid", "vector_exact"):
        rankings["exact"] = await _exact_ranks(session, query_text, include_repealed, codes)

    fused = rrf(rankings, rrf_k)
    if not fused:
        return []

    rows = await session.execute(
        select(Chunk.id, Chunk.text, Article.label, Article.title, Article.path)
        .add_columns(Article.status, Article.url)
        .join(Article)
        .where(Chunk.id.in_(fused))
    )
    best: dict[str, Hit] = {}
    for row in rows:
        score, signals = fused[row.id]
        hit = best.get(row.label)
        if hit is None or score > hit.score:
            best[row.label] = Hit(
                label=row.label,
                title=row.title,
                path=row.path,
                status=row.status,
                url=row.url,
                text=row.text,
                score=score,
                signals=signals,
            )
    ranked = sorted(best.values(), key=lambda h: (-h.score, h.label))
    return ranked[:top_k]


async def get_article(session: AsyncSession, label: str) -> Article | None:
    return await session.scalar(select(Article).where(Article.label == label))


async def find_article(session: AsyncSession, number: str, code: str = "CST") -> Article | None:
    normalized = re.sub(r"[\s-]", "", number).upper()
    return await session.scalar(
        select(Article)
        .join(Document)
        .where(Document.code == code.upper(), Article.number == normalized)
    )


async def corpus_stats(session: AsyncSession) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    rows = await session.execute(
        select(Document.code, func.count(Article.id)).join(Article).group_by(Document.code)
    )
    for code, count in rows:
        counts[code] = count
    return dict(counts)
