"""From a question to a checked answer: the one place where the stages are put together.

    question -> retrieve (search, rerank) -> enough evidence? -> ask the model -> check the answer

There are three outcomes, and a fourth when the model cannot help:

* answered: the model wrote an answer, and the checks listed anything that needs a second look;
* abstained: the best passage scored below the evidence floor, or the model itself said the
  passages do not contain the answer;
* search-only: the model could not be reached or twice replied in a form that cannot be read, so
  the person gets the closest passages and no answer.

The same `RAGService` serves the command line, the web API and the tests.
"""

import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from orbitdocs.corpus import load_manifest
from orbitdocs.embed import make_embedder
from orbitdocs.generate.check import check_answer, extract_markers
from orbitdocs.generate.llm import (
    LLMClient,
    LLMUnavailable,
    OpenAICompatClient,
    ReplyError,
    generate_reply,
)
from orbitdocs.generate.prompt import (
    ABSTAIN_FALLBACK,
    ANSWER_TOKENS,
    build_abstain_messages,
    build_messages,
    fit_hits,
)
from orbitdocs.retrieve import RetrievalResult, Retriever, make_reranker
from orbitdocs.settings import Settings
from orbitdocs.store import IndexMismatchError, VectorStore
from orbitdocs.types import Chunk, DocumentSpec, Hit


class Retrieving(Protocol):
    def get_chunk(self, chunk_id: str) -> Chunk | None: ...

    def retrieve_detailed(
        self, question: str, doc_ids: Collection[str] | None = None
    ) -> RetrievalResult: ...


@dataclass(frozen=True)
class Citation:
    """A passage the answer cites: `marker` is "C1" for the marker `[C1]`."""

    marker: str
    chunk: Chunk


@dataclass
class Answer:
    """What `ask` returns. `text` is empty when `search_only` is true.

    `warnings` are codes: those of `generate.check` (`unknown_marker:C9`, `uncited_sentence:...`,
    `number_not_in_sources:7`) and three of this module's own: `model_unavailable`, `bad_reply`
    and `prompt_near_window_limit`. `hits` are all the passages the search kept, best first,
    including any that were too long to send to the model. `timings` are seconds per stage.
    `prompt_chars` and `prompt_tokens` (as the model server counted them, when it says) size the
    prompt that was sent, so characters per token can be worked out for a language.
    """

    text: str
    abstained: bool
    search_only: bool
    warnings: list[str]
    citations: list[Citation]
    hits: list[Hit]
    timings: dict[str, float] = field(default_factory=dict)
    prompt_chars: int = 0
    prompt_tokens: int | None = None


# A refusal shorter than this cannot be a sentence: a small model sometimes puts one stray word
# ("abstain") in the reply. The number is a rough guard, not a measured value; a one-line refusal
# in a script with very short words is replaced by the fixed English sentence, which is safe.
MIN_REFUSAL_CHARS = 10


def _refusal(text: str) -> str:
    """The model's refusal message, or the fixed sentence when it is not a sentence."""
    text = text.strip()
    return text if len(text) >= MIN_REFUSAL_CHARS else ABSTAIN_FALLBACK


class RAGService:
    def __init__(
        self,
        retriever: Retrieving,
        llm: LLMClient,
        documents: Mapping[str, DocumentSpec],
        evidence_floor: float,
        max_question_chars: int = 2000,
        context_tokens: int = 4096,
        close: Callable[[], None] | None = None,
    ) -> None:
        self._retriever = retriever
        self._llm = llm
        self.documents = documents
        self.evidence_floor = evidence_floor
        self.max_question_chars = max_question_chars
        self.context_tokens = context_tokens
        self._close = close

    def ask(self, question: str, doc_ids: Collection[str] | None = None) -> Answer:
        """Answer from the documents, or say that they do not contain the answer.

        Raises `ValueError` for an empty or too long question and for an unknown document id,
        before anything is searched or sent to the model.
        """
        question, chosen = self._validate(question, doc_ids)
        retrieval = self._retriever.retrieve_detailed(question, chosen)
        hits = retrieval.reranked
        started = time.perf_counter()
        if not hits or max(hit.score for hit in hits) < self.evidence_floor:
            answer = self._refuse(question, hits)
        else:
            answer = self._write(question, hits)
        answer.timings = {**retrieval.timings, "model": time.perf_counter() - started}
        return answer

    def search(self, question: str, doc_ids: Collection[str] | None = None) -> list[Hit]:
        """The best passages for the question, with no answer and no model call."""
        question, chosen = self._validate(question, doc_ids)
        return self._retriever.retrieve_detailed(question, chosen).reranked

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        """A passage of the index by its id (the preview uses it to find a cited passage)."""
        return self._retriever.get_chunk(chunk_id)

    def close(self) -> None:
        """Release the index folder, which only one process can hold open at a time."""
        if self._close is not None:
            self._close()

    def _validate(
        self, question: str, doc_ids: Collection[str] | None
    ) -> tuple[str, list[str] | None]:
        question = question.strip()
        if not question:
            raise ValueError("the question is empty")
        if len(question) > self.max_question_chars:
            raise ValueError(
                f"the question is {len(question)} characters long; the limit is "
                f"{self.max_question_chars}"
            )
        unknown = sorted(set(doc_ids or ()) - self.documents.keys())
        if unknown:
            raise ValueError(
                f"unknown document id(s): {', '.join(map(repr, unknown))}. "
                f"Choose from: {', '.join(self.documents)}."
            )
        return question, (list(doc_ids) if doc_ids else None)

    def _refuse(self, question: str, hits: list[Hit]) -> Answer:
        """No passage is good enough: ask the model only for one sentence saying so, in the
        language of the question, with no passages in the prompt."""
        warnings: list[str] = []
        try:
            text = self._llm.complete(build_abstain_messages(question)).strip()
        except LLMUnavailable:
            text = ""
            warnings.append("model_unavailable")
        return Answer(_refusal(text), True, False, warnings, [], hits)

    def _write(self, question: str, hits: list[Hit]) -> Answer:
        # Only the passages that fit the model's window are sent, so [Cn] counts those.
        sent = fit_hits(question, hits, self.documents, self.context_tokens)
        messages = build_messages(question, sent, self.documents)
        try:
            reply = generate_reply(self._llm, messages)
        except LLMUnavailable:
            return Answer("", False, True, ["model_unavailable"], [], hits)
        except ReplyError:
            return Answer("", False, True, ["bad_reply"], [], hits)
        warnings: list[str] = []
        usage = self._llm.last_usage
        prompt_chars = sum(len(message["content"]) for message in messages)
        prompt_tokens = usage.prompt_tokens if usage is not None else None
        if prompt_tokens is not None and prompt_tokens + ANSWER_TOKENS > self.context_tokens:
            warnings.append("prompt_near_window_limit")
        if reply.abstain:
            text = _refusal(reply.answer)
            return Answer(text, True, False, warnings, [], hits, {}, prompt_chars, prompt_tokens)
        warnings = [*check_answer(reply.answer, sent, self.documents), *warnings]
        citations = [
            Citation(f"C{number}", sent[number - 1].chunk)
            for number in extract_markers(reply.answer)
            if 1 <= number <= len(sent)
        ]
        return Answer(
            reply.answer, False, False, warnings, citations, hits, {}, prompt_chars, prompt_tokens
        )


def build_service(settings: Settings) -> RAGService:
    """The service the settings describe. Raises `ManifestError`, `ValueError` (an unknown
    embedder or reranker), `IndexMismatchError` (no index, or one built by another embedder) or
    `IndexLockedError`; call `close()` when done."""
    documents = {spec.id: spec for spec in load_manifest(settings.corpus_path)}
    embedder = make_embedder(settings)
    reranker = make_reranker(settings)
    if not settings.index_dir.exists():  # opening it would create an empty one
        raise IndexMismatchError("There is no index yet. Run `orbitdocs build` to create it.")
    store = VectorStore(settings.index_dir)
    try:
        store.assert_compatible(embedder.name)
        retriever = Retriever(
            embedder, store, reranker, search_k=settings.search_k, context_k=settings.context_k
        )
        llm = OpenAICompatClient(
            settings.llm_base_url,
            settings.llm_api_key,
            settings.llm_model,
            timeout=settings.llm_timeout_s,
        )
    except Exception:
        store.close()
        raise
    return RAGService(
        retriever,
        llm,
        documents,
        evidence_floor=settings.evidence_floor,
        max_question_chars=settings.max_question_chars,
        context_tokens=settings.llm_context_tokens,
        close=store.close,
    )
