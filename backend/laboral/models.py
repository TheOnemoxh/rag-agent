"""Database schema: the legal corpus, conversations and agent traces."""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Computed,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from laboral.config import get_settings


class Base(DeclarativeBase):
    pass


class Document(Base):
    """A law or code, e.g. the Código Sustantivo del Trabajo."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(32), unique=True)
    title: Mapped[str] = mapped_column(String(300))
    source_url: Mapped[str] = mapped_column(String(500))
    retrieved_on: Mapped[date | None] = mapped_column(Date)

    articles: Mapped[list[Article]] = relationship(back_populates="document")


class Article(Base):
    """One article of a law: the unit the agent cites."""

    __tablename__ = "articles"

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    label: Mapped[str] = mapped_column(String(48), unique=True)  # citable id, e.g. CST-64
    number: Mapped[str] = mapped_column(String(16))
    title: Mapped[str] = mapped_column(String(500))
    path: Mapped[str] = mapped_column(String(600))  # Libro > Título > Capítulo
    text: Mapped[str] = mapped_column(Text)
    notes: Mapped[list[str]] = mapped_column(JSONB, default=list)
    status: Mapped[str] = mapped_column(String(16), default="vigente")  # vigente | derogado
    url: Mapped[str] = mapped_column(String(500))
    position: Mapped[int] = mapped_column(Integer)

    document: Mapped[Document] = relationship(back_populates="articles")
    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="article", cascade="all, delete-orphan", order_by="Chunk.ordinal"
    )

    __table_args__ = (Index("ix_articles_document_id", "document_id"),)


class Chunk(Base):
    """A searchable piece of an article (the whole article unless it is long)."""

    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    article_id: Mapped[int] = mapped_column(ForeignKey("articles.id", ondelete="CASCADE"))
    ordinal: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String(64))
    embedding_model: Mapped[str] = mapped_column(String(120))
    embedding: Mapped[list[float]] = mapped_column(Vector(get_settings().embedding_dim))
    tsv: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('spanish', immutable_unaccent(search_text))", persisted=True),
    )
    search_text: Mapped[str] = mapped_column(Text)  # title + text, what full-text search sees

    article: Mapped[Article] = relationship(back_populates="chunks")

    __table_args__ = (
        Index("ix_chunks_article_id", "article_id"),
        Index("ix_chunks_tsv", "tsv", postgresql_using="gin"),
        Index(
            "ix_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    # Provider-neutral transcript, append-only so cached prompts and reasoning stay valid.
    transcript: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    turns: Mapped[int] = mapped_column(Integer, default=0)


class Trace(Base):
    """Everything one question cost and did: steps, tools, tokens, latency."""

    __tablename__ = "traces"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("conversations.id", ondelete="SET NULL"), index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text, default="")
    provider: Mapped[str] = mapped_column(String(32))
    model: Mapped[str] = mapped_column(String(80))
    # ok | error | refused | budget | truncated | cancelled
    status: Mapped[str] = mapped_column(String(16))
    steps: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    citations: Mapped[list[str]] = mapped_column(JSONB, default=list)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Numeric(10, 6), default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
