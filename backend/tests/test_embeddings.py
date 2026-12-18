import math
from types import SimpleNamespace

import pytest

from laboral.config import Settings
from laboral.embeddings import GeminiEmbedder, HashingEmbedder, build_embedder


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


async def test_hashing_is_deterministic_and_normalized():
    embedder = HashingEmbedder(64)
    a = await embedder.embed_query("Indemnización por despido")
    b = (await embedder.embed_documents(["indemnizacion por despido"]))[0]
    assert a == b  # accents and case are folded
    assert math.isclose(sum(x * x for x in a), 1.0, rel_tol=1e-9)


async def test_hashing_similarity_tracks_overlap():
    embedder = HashingEmbedder(384)
    q = embedder.embed("cesantías del trabajador")
    near = embedder.embed("auxilio de cesantías para el trabajador")
    far = embedder.embed("jornada nocturna y recargos")
    assert cosine(q, near) > cosine(q, far)
    assert embedder.embed("") == [0.0] * 384


class FakeModels:
    def __init__(self):
        self.calls = []

    async def embed_content(self, model, contents, config):
        self.calls.append((model, len(contents), config.task_type, config.output_dimensionality))
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0]) for _ in contents])


async def test_gemini_embedder_batches_and_normalizes():
    models = FakeModels()
    client = SimpleNamespace(aio=SimpleNamespace(models=models))
    embedder = GeminiEmbedder("gemini-embedding-2", 2, client)
    vectors = await embedder.embed_documents([f"t{i}" for i in range(150)])
    assert len(vectors) == 150
    assert vectors[0] == pytest.approx([0.6, 0.8])
    assert [c[1] for c in models.calls] == [100, 50]
    assert models.calls[0][2] == "RETRIEVAL_DOCUMENT"
    assert await embedder.embed_query("x") == pytest.approx([0.6, 0.8])
    assert models.calls[-1][2] == "RETRIEVAL_QUERY"


def test_build_embedder():
    assert isinstance(build_embedder(Settings(embedding_provider="hashing")), HashingEmbedder)
    gemini = build_embedder(Settings(embedding_provider="gemini", gemini_api_key="k"))
    assert isinstance(gemini, GeminiEmbedder)


async def test_local_embedder_wraps_fastembed(monkeypatch):
    import numpy as np

    import fastembed

    class FakeTextEmbedding:
        def __init__(self, model_name):
            self.model_name = model_name

        def embed(self, texts, batch_size):
            return (np.array([float(len(t)), 1.0]) for t in texts)

    monkeypatch.setattr(fastembed, "TextEmbedding", FakeTextEmbedding)
    embedder = build_embedder(Settings(embedding_provider="local", embedding_dim=2))
    assert embedder.name == Settings().embedding_model
    assert await embedder.embed_documents(["ab", "abc"]) == [[2.0, 1.0], [3.0, 1.0]]
    assert await embedder.embed_query("abcd") == [4.0, 1.0]
