"""Text embeddings behind one small interface.

* ``local``: a multilingual sentence-transformers model run with ONNX (fastembed),
  no API key and no cost. The default for Docker and CI.
* ``gemini``: Google's embedding API, for hosts too small to run a model.
* ``hashing``: deterministic feature hashing. No model download; used by the unit
  tests and as a baseline in the evaluation.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import math
import re
from collections.abc import Sequence
from typing import Any, Protocol

from laboral.config import Settings
from laboral.corpus.parser import fold

_TOKEN = re.compile(r"[a-z0-9ñ]+")


class Embedder(Protocol):
    name: str
    dim: int

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


def _l2(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class HashingEmbedder:
    """Bag of word stems and bigrams hashed into a fixed number of buckets."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> list[str]:
        words = [w[:6] for w in _TOKEN.findall(fold(text)) if len(w) > 2]
        return words + [f"{a}_{b}" for a, b in itertools.pairwise(words)]

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for feature in self._features(text):
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            vector[bucket] += 1.0 if digest[4] & 1 else -1.0
        return _l2(vector)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self.embed(text)


class LocalEmbedder:
    """fastembed (ONNX Runtime) on the CPU; the model is downloaded once and cached."""

    def __init__(self, model: str, dim: int) -> None:
        from fastembed import TextEmbedding  # optional dependency, imported lazily

        self.name = model
        self.dim = dim
        self._model = TextEmbedding(model_name=model)

    def _run(self, texts: Sequence[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(list(texts), batch_size=32)]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._run, texts)

    async def embed_query(self, text: str) -> list[float]:
        return (await asyncio.to_thread(self._run, [text]))[0]


class GeminiEmbedder:
    def __init__(self, model: str, dim: int, client: Any) -> None:
        self.name = model
        self.dim = dim
        self._client = client

    async def _embed(self, texts: Sequence[str], task: str) -> list[list[float]]:
        from google.genai import types

        vectors: list[list[float]] = []
        for start in range(0, len(texts), 100):
            response = await self._client.aio.models.embed_content(
                model=self.name,
                contents=list(texts[start : start + 100]),
                config=types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim),
            )
            vectors.extend(_l2(list(e.values)) for e in response.embeddings)
        return vectors

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts, "RETRIEVAL_DOCUMENT")

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], "RETRIEVAL_QUERY"))[0]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "hashing":
        return HashingEmbedder(settings.embedding_dim)
    if settings.embedding_provider == "gemini":
        from google import genai

        key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None
        return GeminiEmbedder(
            settings.gemini_embedding_model, settings.embedding_dim, genai.Client(api_key=key)
        )
    return LocalEmbedder(settings.embedding_model, settings.embedding_dim)
