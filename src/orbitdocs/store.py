"""The vector index: Qdrant in local folder mode (or in memory, for tests).

One collection holds one point per chunk, with the whole chunk as its payload, so a search hit is
a ready-made `Chunk`. A second one-point collection records which embedder built the index, so a
search with a different model is refused instead of returning meaningless neighbours.
"""

import hashlib
import shutil
import uuid
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from orbitdocs.types import Chunk, Hit

_META_POINT_ID = 1
_BATCH = 256


class IndexMismatchError(Exception):
    """The index is missing, or was built by a different embedder than the one configured."""


class IndexLockedError(Exception):
    """The index folder cannot be used: another process has it open (local mode allows one at a
    time), or it cannot be cleared for a rebuild."""


# What Qdrant's local mode writes into its folder; anything else means this is not an index.
_QDRANT_FILES = {"meta.json", ".lock", "collection"}


def fingerprint(chunks: Sequence[Chunk]) -> str:
    """A short hash of every chunk's content. Independent of the order of the chunks."""
    lines = sorted(
        "\x1f".join([c.id, c.doc_id, str(c.page), c.heading, c.kind, c.language, c.text])
        for c in chunks
    )
    return hashlib.sha256("\x1e".join(lines).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class IndexMeta:
    embedder: str
    dim: int
    fingerprint: str
    count: int


class VectorStore:
    """`path=None` keeps the index in memory."""

    def __init__(self, path: Path | None, collection: str = "orbitdocs") -> None:
        self._collection = collection
        self._meta_collection = f"{collection}_meta"
        self._path = path
        self._client = self._open()

    def _open(self) -> QdrantClient:
        try:
            return QdrantClient(path=str(self._path)) if self._path else QdrantClient(":memory:")
        except RuntimeError as error:
            if "already accessed" in str(error):
                raise IndexLockedError(
                    f"{self._path} is in use by another orbitdocs process. Stop it (the web app, "
                    "or another command) and try again."
                ) from error
            raise

    def recreate(self, dim: int) -> None:
        """Delete everything and start an empty index for vectors of `dim` numbers."""
        if self._path is None:
            for name in (self._collection, self._meta_collection):
                if self._client.collection_exists(name):
                    self._client.delete_collection(name)
        else:
            self._clear_folder(self._path)
        self._create(dim)

    def _clear_folder(self, path: Path) -> None:
        # Qdrant's own delete_collection leaves the files in place when it cannot remove them
        # (Windows keeps a file locked while it is open) and then loads the old points back. So
        # the client is closed first and the folder removed here, where a failure is loud.
        if {entry.name for entry in path.iterdir()} - _QDRANT_FILES:
            raise IndexLockedError(
                f"{path} holds files that are not part of an index, so it will not be cleared."
            )
        self._client.close()
        try:
            shutil.rmtree(path)
        except OSError as error:
            raise IndexLockedError(
                f"Could not clear {path} ({error}). Close anything that is using it and try again."
            ) from error
        self._client = self._open()

    def index(
        self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]], meta: IndexMeta
    ) -> None:
        """Add (or replace) the chunks and record `meta`. Point ids come from chunk ids."""
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        if not self._client.collection_exists(self._collection):
            self._create(meta.dim)
        for start in range(0, len(chunks), _BATCH):
            points = [
                models.PointStruct(
                    id=_point_id(chunk.id), vector=list(vector), payload=asdict(chunk)
                )
                for chunk, vector in zip(
                    chunks[start : start + _BATCH], vectors[start : start + _BATCH], strict=True
                )
            ]
            self._client.upsert(self._collection, points=points)
        self._client.upsert(
            self._meta_collection,
            points=[models.PointStruct(id=_META_POINT_ID, vector=[1.0], payload=asdict(meta))],
        )

    def search(
        self, vector: Sequence[float], k: int, doc_ids: Collection[str] | None = None
    ) -> list[Hit]:
        """The `k` chunks nearest to `vector`, best first, optionally only from `doc_ids`."""
        if not self._client.collection_exists(self._collection):
            return []
        only = None
        if doc_ids is not None:
            condition = models.FieldCondition(
                key="doc_id", match=models.MatchAny(any=list(doc_ids))
            )
            only = models.Filter(must=[condition])
        response = self._client.query_points(
            self._collection, query=list(vector), query_filter=only, limit=k, with_payload=True
        )
        return [
            Hit(chunk=_to_chunk(point.payload or {}), score=float(point.score))
            for point in response.points
        ]

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        if not self._client.collection_exists(self._collection):
            return None
        found = self._client.retrieve(
            self._collection, ids=[_point_id(chunk_id)], with_payload=True
        )
        return _to_chunk(found[0].payload or {}) if found else None

    def read_meta(self) -> IndexMeta | None:
        if not self._client.collection_exists(self._meta_collection):
            return None
        found = self._client.retrieve(
            self._meta_collection, ids=[_META_POINT_ID], with_payload=True
        )
        if not found or not found[0].payload:
            return None
        return IndexMeta(**found[0].payload)

    def assert_compatible(self, embedder_name: str) -> None:
        """Raise `IndexMismatchError` unless the index was built with `embedder_name`."""
        meta = self.read_meta()
        if meta is None:
            raise IndexMismatchError("There is no index yet. Run `orbitdocs build` to create it.")
        if meta.embedder != embedder_name:
            raise IndexMismatchError(
                f"The index was built with the {meta.embedder!r} embedder, but "
                f"{embedder_name!r} is configured. Run `orbitdocs build` to rebuild it."
            )

    def count(self) -> int:
        if not self._client.collection_exists(self._collection):
            return 0
        return self._client.count(self._collection, exact=True).count

    def close(self) -> None:
        self._client.close()

    def _create(self, dim: int) -> None:
        self._client.create_collection(
            self._collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        self._client.create_collection(
            self._meta_collection,
            vectors_config=models.VectorParams(size=1, distance=models.Distance.COSINE),
        )


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def _to_chunk(payload: Mapping[str, Any]) -> Chunk:
    return Chunk(
        id=payload["id"],
        doc_id=payload["doc_id"],
        page=payload["page"],
        heading=payload["heading"],
        kind=payload["kind"],
        language=payload["language"],
        text=payload["text"],
    )
