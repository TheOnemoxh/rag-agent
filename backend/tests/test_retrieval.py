import pytest

from laboral import retrieval
from laboral.config import get_settings
from laboral.corpus.fetch import load_corpus
from laboral.embeddings import HashingEmbedder
from laboral.ingest import IngestReport, chunk_article, ingest_corpus, split_article


async def test_ingest_is_idempotent(session, corpus_dir, embedder):
    report = await ingest_corpus(session, corpus_dir, embedder)
    assert report.chunks_embedded == 0
    assert report.chunks_unchanged > 0
    assert report.articles == 13


async def test_changing_the_model_reembeds(session, corpus_dir):
    other = HashingEmbedder(get_settings().embedding_dim)
    other.name = "hashing-other"
    report = await ingest_corpus(session, corpus_dir, other)
    assert report.chunks_unchanged == 0
    assert report.chunks_embedded >= report.articles
    # restore the original embeddings for the other tests
    await ingest_corpus(session, corpus_dir, HashingEmbedder(get_settings().embedding_dim))


async def test_removed_articles_are_deleted(session, corpus_dir, embedder, tmp_path):
    documents = load_corpus(corpus_dir)
    cst = next(d for d in documents if d.code == "CST")
    cst.articles = [a for a in cst.articles if a.number != "65"]
    (tmp_path / "CST.json").write_text(cst.model_dump_json(), "utf-8")
    from laboral.ingest import ingest_document

    report = IngestReport()
    await ingest_document(session, cst, embedder, report)
    await session.commit()
    assert report.articles_removed == 1
    assert await retrieval.get_article(session, "CST-65") is None
    await ingest_corpus(session, corpus_dir, embedder)
    assert await retrieval.get_article(session, "CST-65") is not None


def test_split_article_keeps_short_text_whole():
    assert split_article("corto") == ["corto"]


def test_split_article_breaks_long_text_by_paragraph():
    text = "\n".join(f"Inciso {i}. " + "palabra " * 60 for i in range(8))
    text += "\nPARAGRAFO. " + "texto " * 400
    chunks = split_article(text)
    assert len(chunks) > 2
    assert all(len(c) <= 1600 for c in chunks)
    assert "".join(chunks).replace("\n", "").replace(" ", "") == text.replace("\n", "").replace(
        " ", ""
    )


def test_chunk_article_adds_heading_for_embedding(corpus_dir):
    cst = next(d for d in load_corpus(corpus_dir) if d.code == "CST")
    article = next(a for a in cst.articles if a.number == "64")
    chunk = chunk_article(cst, article)[0]
    assert chunk.embed_text.startswith("Código Sustantivo del Trabajo. Artículo 64.")
    assert chunk.search_text.startswith(article.title)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("¿Qué dice el art. 64?", ["64"]),
        ("artículos 64 y 65 del código", ["64", "65"]),
        ("articulo 161-A", ["161A"]),
        ("Arts 186, 189", ["186", "189"]),
        ("sin referencia", []),
    ],
)
def test_article_refs(query, expected):
    assert retrieval.article_refs(query) == expected


async def test_exact_reference_ranks_first(session, embedder):
    hits = await retrieval.search(session, embedder, "¿Qué dice el artículo 65?")
    assert hits[0].label == "CST-65"
    assert "exact" in hits[0].signals


async def test_fulltext_handles_missing_accents(session, embedder):
    hits = await retrieval.search(
        session, embedder, "indemnizacion por despido sin justa causa", strategy="fulltext"
    )
    assert hits and hits[0].label == "CST-64"
    assert set(hits[0].signals) == {"fulltext"}


async def test_vector_and_hybrid_find_severance_terms(session, embedder):
    vector = await retrieval.search(
        session, embedder, "auxilio de cesantía un mes de salario", strategy="vector"
    )
    assert "CST-249" in [h.label for h in vector[:3]]
    hybrid = await retrieval.search(session, embedder, "intereses sobre las cesantías 12% anual")
    assert hybrid[0].label == "L52_1975-1"


async def test_repealed_articles_are_filtered(session, embedder):
    hits = await retrieval.search(session, embedder, "artículo 99 derogado", top_k=20)
    assert "CST-99" not in [h.label for h in hits]
    hits = await retrieval.search(
        session, embedder, "artículo 99 derogado", top_k=20, include_repealed=True
    )
    assert "CST-99" in [h.label for h in hits]


async def test_code_filter_and_empty_result(session, embedder):
    hits = await retrieval.search(session, embedder, "intereses cesantía", codes=["L52_1975"])
    assert hits and all(h.label.startswith("L52_1975") for h in hits)
    assert await retrieval.search(session, embedder, "zzzz qqqq", strategy="fulltext") == []


def test_rrf_weights_exact_matches():
    fused = retrieval.rrf({"vector": [1, 2], "exact": [2]}, k=60)
    assert fused[2][0] > fused[1][0]
    assert fused[2][1] == {"vector": 2, "exact": 1}


async def test_find_article_and_stats(session):
    article = await retrieval.find_article(session, "161-a")
    assert article is not None and article.label == "CST-161A"
    assert await retrieval.find_article(session, "1", "L52_1975") is not None
    assert await retrieval.corpus_stats(session) == {"CST": 11, "L52_1975": 2}


def test_article_refs_stay_fast_on_hostile_input():
    import time

    started = time.perf_counter()
    retrieval.article_refs("art " + "1 " * 5000 + "x")
    retrieval.article_refs("arts " + "1, " * 5000 + "!")
    retrieval.article_refs("art 1" + " " * 20_000 + "-")  # ~4 s with the old pattern
    assert time.perf_counter() - started < 0.5
