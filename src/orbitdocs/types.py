"""The plain data every stage passes along: a document, a passage of it, and a search hit.

Keeping these in one small module means the stages (ingest, index, retrieve, generate) agree on
the shape of the data without importing each other.
"""

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class DocumentSpec:
    """One source PDF, as listed in `config/corpus.toml`."""

    id: str
    title: str
    short_title: str
    file: str
    language: str = "en"
    source_url: str | None = None
    license: str | None = None
    # PDF pages (1-based) with no useful text: covers, contents, drawings.
    skip_pages: frozenset[int] = field(default_factory=frozenset)


@dataclass(frozen=True)
class Chunk:
    """A passage of one document. It never crosses a page, so `page` is exact."""

    id: str
    doc_id: str
    page: int
    heading: str
    kind: Literal["text", "table"]
    language: str
    text: str


@dataclass(frozen=True)
class Hit:
    """A chunk with a score: cosine similarity from vector search, or the reranker's score in
    [0, 1] once the hit has been reranked."""

    chunk: Chunk
    score: float
