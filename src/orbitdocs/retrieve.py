"""Finding the passages that answer a question: vector search, then a closer reading.

1. The question is embedded and the vector store returns the `search_k` nearest chunks (20).
   Comparing two stored vectors is fast but coarse.
2. A reranker reads the question together with each of those chunks and scores the pair. That is
   slower and sharper, so it only sees the 20. The best `context_k` (5) are kept.

The reranker's top score also decides, later, whether there is enough evidence to answer at all.
"""

import re
import time
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from orbitdocs.embed import Embedder, embedding_text
from orbitdocs.settings import Settings
from orbitdocs.store import VectorStore
from orbitdocs.types import Chunk, Hit


class Reranker(Protocol):
    """Scores how well each passage answers the question, from 0 (not at all) to 1."""

    name: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class LexicalReranker:
    """The share of the question's words that the passage contains. A test stand-in: it knows
    nothing about meaning, and nothing about other languages."""

    name = "lexical"

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        wanted = set(re.findall(r"\w+", query.lower()))
        if not wanted:
            return [0.0] * len(passages)
        return [
            len(wanted & set(re.findall(r"\w+", passage.lower()))) / len(wanted)
            for passage in passages
        ]


class CrossEncoderReranker:
    """BAAI/bge-reranker-v2-m3, loaded on first use.

    It is used the way the model card shows: the question and the passage go in as one pair, cut
    to `max_length` tokens (512 is the length the card's own example uses), and the model returns
    one raw score (a logit). A sigmoid turns it into a number between 0 and 1. The CrossEncoder
    class of sentence-transformers is avoided on purpose: it applies a sigmoid by itself for this
    kind of model, under a parameter name that differs between versions, which makes a second
    sigmoid easy to add by mistake.
    """

    name = "bge-reranker-v2-m3"

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        max_length: int = 512,
        batch_size: int = 8,
    ) -> None:
        self._model_name = model_name
        self._max_length = max_length
        self._batch_size = batch_size
        self._loaded: tuple[Any, Any, str] | None = None

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        tokenizer, model, device = self._load()
        import torch

        scores: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(passages), self._batch_size):
                batch = passages[start : start + self._batch_size]
                inputs = tokenizer(
                    [[query, passage] for passage in batch],
                    padding=True,
                    truncation=True,
                    max_length=self._max_length,
                    return_tensors="pt",
                ).to(device)
                logits = model(**inputs, return_dict=True).logits.view(-1).float()
                scores.extend(float(x) for x in torch.sigmoid(logits).tolist())
        return scores

    def _load(self) -> tuple[Any, Any, str]:
        if self._loaded is None:
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except ImportError as error:
                raise RuntimeError(
                    "The reranker needs transformers and torch: run "
                    "`pip install transformers torch` (sentence-transformers installs both)."
                ) from error
            device = "cuda" if torch.cuda.is_available() else "cpu"
            tokenizer = AutoTokenizer.from_pretrained(self._model_name)
            model = AutoModelForSequenceClassification.from_pretrained(self._model_name)
            model.to(device)
            model.eval()
            self._loaded = (tokenizer, model, device)
        return self._loaded


_RERANKERS = ("bge-reranker-v2-m3", "lexical")


def make_reranker(settings: Settings) -> Reranker:
    """The reranker named by `ORBITDOCS_RERANKER`."""
    if settings.reranker == "bge-reranker-v2-m3":
        return CrossEncoderReranker()
    if settings.reranker == "lexical":
        return LexicalReranker()
    raise ValueError(
        f"unknown reranker {settings.reranker!r}; choose one of: {', '.join(_RERANKERS)}"
    )


@dataclass(frozen=True)
class RetrievalResult:
    """Both stages, so a bad answer can be traced to the stage that went wrong.

    `dense` is the vector search order with cosine scores; `reranked` is the kept chunks, best
    first, with the reranker's scores. `timings` are seconds per stage ("embed", "search",
    "rerank"); in a fresh process the first call includes loading each model.
    """

    dense: list[Hit]
    reranked: list[Hit]
    timings: dict[str, float] = field(default_factory=dict)


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        reranker: Reranker,
        search_k: int = 20,
        context_k: int = 5,
    ) -> None:
        if not 1 <= context_k <= search_k:
            raise ValueError(
                f"context_k ({context_k}) must be at least 1 and not larger than "
                f"search_k ({search_k})"
            )
        self._embedder = embedder
        self._store = store
        self._reranker = reranker
        self._search_k = search_k
        self._context_k = context_k

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        """A passage of the index by its id, or None."""
        return self._store.get_chunk(chunk_id)

    def retrieve(self, question: str, doc_ids: Collection[str] | None = None) -> list[Hit]:
        """The best `context_k` chunks for the question, best first."""
        return self.retrieve_detailed(question, doc_ids).reranked

    def retrieve_detailed(
        self, question: str, doc_ids: Collection[str] | None = None
    ) -> RetrievalResult:
        question = question.strip()
        if not question:
            raise ValueError("the question is empty")
        self._store.assert_compatible(self._embedder.name)
        started = time.perf_counter()
        vector = self._embedder.embed([question])[0]
        embedded = time.perf_counter()
        dense = self._store.search(vector, self._search_k, doc_ids)
        searched = time.perf_counter()
        scores = self._reranker.score(question, [embedding_text(hit.chunk) for hit in dense])
        reranked_at = time.perf_counter()
        # sorted() is stable: chunks with equal scores keep their vector-search order.
        ranked = sorted(zip(dense, scores, strict=True), key=lambda pair: pair[1], reverse=True)
        reranked = [Hit(hit.chunk, score) for hit, score in ranked[: self._context_k]]
        timings = {
            "embed": embedded - started,
            "search": searched - embedded,
            "rerank": reranked_at - searched,
        }
        return RetrievalResult(dense, reranked, timings)
