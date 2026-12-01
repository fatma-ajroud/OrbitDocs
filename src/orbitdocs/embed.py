"""Turning text into vectors.

`BgeM3Embedder` is the real one: BGE-M3 reads about a hundred languages and puts a question and a
passage that mean the same thing close together even when they are in different languages, which
is what lets a French or Spanish question find an English passage. It runs locally through
sentence-transformers.

`HashingEmbedder` is a stand-in for tests: no model, no download, same interface. It only knows
which words two texts share, so it cannot match across languages. It is never used for answers.
"""

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Any, Protocol

from orbitdocs.settings import Settings
from orbitdocs.types import Chunk


class Embedder(Protocol):
    """Anything that turns texts into unit-length vectors of one fixed size."""

    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def embedding_text(chunk: Chunk) -> str:
    """What gets embedded for a chunk: its heading path, then its text.

    The heading is context the passage does not repeat ("2.2 Mechanical > Rails"), and it helps
    a short passage match a question about its topic. The stored chunk is not changed.
    """
    return f"{chunk.heading}\n{chunk.text}" if chunk.heading else chunk.text


class HashingEmbedder:
    """Bag of words hashed into `dim` buckets. Deterministic, offline, test-only."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in re.findall(r"\w+", text.lower()):
            digest = hashlib.sha1(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            vector[bucket] += 1.0 if digest[4] % 2 == 0 else -1.0
        length = math.sqrt(sum(x * x for x in vector))
        if length == 0:  # no words, or the signs cancelled exactly: still a unit vector
            vector[0], length = 1.0, 1.0
        return [x / length for x in vector]


class BgeM3Embedder:
    """BAAI/bge-m3 dense vectors. The model is loaded on first use, not when this is created."""

    name = "bge-m3"
    dim = 1024

    def __init__(self, model_name: str = "BAAI/bge-m3", batch_size: int = 16) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._model: Any = None

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._load().encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in vector] for vector in vectors]

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise RuntimeError(
                    "The bge-m3 embedder needs sentence-transformers: "
                    "run `pip install sentence-transformers`."
                ) from error
            self._model = SentenceTransformer(self._model_name)
        return self._model


_EMBEDDERS = ("bge-m3", "hashing-256")


def make_embedder(settings: Settings) -> Embedder:
    """The embedder named by `ORBITDOCS_EMBEDDER`."""
    if settings.embedder == "bge-m3":
        return BgeM3Embedder()
    if settings.embedder == "hashing-256":
        return HashingEmbedder()
    raise ValueError(
        f"unknown embedder {settings.embedder!r}; choose one of: {', '.join(_EMBEDDERS)}"
    )
