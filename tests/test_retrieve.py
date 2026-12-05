"""Retrieval: vector search, then rerank, with a stand-in embedder and reranker."""

import sys
import time
from collections.abc import Sequence

import pytest

from orbitdocs.embed import HashingEmbedder, embedding_text
from orbitdocs.retrieve import (
    CrossEncoderReranker,
    LexicalReranker,
    Retriever,
    make_reranker,
)
from orbitdocs.settings import Settings
from orbitdocs.store import IndexMeta, IndexMismatchError, VectorStore, fingerprint
from orbitdocs.types import Chunk

EMBEDDER = HashingEmbedder()


def chunk(id: str, doc_id: str, text: str, heading: str = "") -> Chunk:
    return Chunk(
        id=id, doc_id=doc_id, page=2, heading=heading, kind="text", language="en", text=text
    )


CHUNKS = [
    chunk("a-mass", "a", "The maximum mass of a 1U CubeSat is 2 kg.", "2.2 Mass"),
    chunk(
        "a-rail", "a", "Rails shall be hard anodized aluminum with a smooth surface.", "2.2 Rails"
    ),
    chunk("a-power", "a", "Batteries shall have two inhibits against inadvertent activation."),
    chunk("b-mass", "b", "A 6U CubeSat may have a mass of up to 12 kg."),
    chunk("b-radio", "b", "Radio licensing is the responsibility of the developer."),
    chunk("b-test", "b", "Vibration testing follows the requirements of the launch provider."),
]
QUESTION = "What is the maximum mass of a 1U CubeSat?"


def indexed_store(
    chunks: Sequence[Chunk] = CHUNKS, embedder_name: str = EMBEDDER.name
) -> VectorStore:
    store = VectorStore(None)
    store.recreate(EMBEDDER.dim)
    vectors = EMBEDDER.embed([embedding_text(c) for c in chunks])
    meta = IndexMeta(embedder_name, EMBEDDER.dim, fingerprint(chunks), len(chunks))
    store.index(chunks, vectors, meta)
    return store


def retriever(
    store: VectorStore | None = None,
    search_k: int = 6,
    context_k: int = 3,
    reranker=None,  # noqa: ANN001
) -> Retriever:
    return Retriever(
        EMBEDDER,
        store or indexed_store(),
        reranker or LexicalReranker(),
        search_k=search_k,
        context_k=context_k,
    )


class LongestFirst:
    """A reranker with an opinion of its own: the longer the passage, the higher the score."""

    name = "longest-first"

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [len(p) / 1000 for p in passages]


class Recording:
    name = "recording"

    def __init__(self) -> None:
        self.seen: list[tuple[str, list[str]]] = []

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.seen.append((query, list(passages)))
        return [0.5] * len(passages)


def test_the_mass_question_gets_the_mass_chunk_first_with_descending_scores() -> None:
    hits = retriever().retrieve(QUESTION)
    assert hits[0].chunk.id == "a-mass"
    assert len(hits) == 3
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_a_document_filter_returns_only_that_documents_chunks() -> None:
    hits = retriever().retrieve(QUESTION, doc_ids={"b"})
    assert hits
    assert {h.chunk.doc_id for h in hits} == {"b"}
    assert hits[0].chunk.id == "b-mass"


def test_fewer_chunks_than_context_k_returns_all_of_them() -> None:
    store = indexed_store(CHUNKS[:2])
    assert len(retriever(store, context_k=5).retrieve(QUESTION)) == 2


def test_an_index_with_no_chunks_returns_nothing() -> None:
    assert retriever(indexed_store([])).retrieve(QUESTION) == []


def test_searching_before_any_index_exists_says_to_build() -> None:
    with pytest.raises(IndexMismatchError, match="orbitdocs build"):
        retriever(VectorStore(None)).retrieve(QUESTION)


def test_an_index_from_another_embedder_is_refused() -> None:
    with pytest.raises(IndexMismatchError, match="orbitdocs build"):
        retriever(indexed_store(embedder_name="bge-m3")).retrieve(QUESTION)


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_an_empty_question_is_an_error(question: str) -> None:
    with pytest.raises(ValueError, match="empty"):
        retriever().retrieve(question)


def test_the_detailed_result_keeps_the_dense_order_and_the_reranked_order() -> None:
    result = retriever(search_k=4, context_k=2, reranker=LongestFirst()).retrieve_detailed(QUESTION)
    assert len(result.dense) == 4
    assert len(result.reranked) == 2
    candidates = {h.chunk.id: len(embedding_text(h.chunk)) for h in result.dense}
    longest_two = sorted(candidates, key=lambda i: candidates[i], reverse=True)[:2]
    assert [h.chunk.id for h in result.reranked] == longest_two
    assert result.reranked[0].score == pytest.approx(
        len(embedding_text(result.reranked[0].chunk)) / 1000
    )


def test_reranked_hits_carry_the_reranker_score_and_dense_hits_the_cosine() -> None:
    result = retriever(reranker=LexicalReranker()).retrieve_detailed(QUESTION)
    top = result.reranked[0]
    assert top.score == pytest.approx(
        LexicalReranker().score(QUESTION, [embedding_text(top.chunk)])[0]
    )
    assert all(-1.0 <= h.score <= 1.0 for h in result.dense)


def test_equal_reranker_scores_keep_the_vector_search_order() -> None:
    result = retriever(context_k=3, reranker=Recording()).retrieve_detailed(QUESTION)
    assert [h.chunk.id for h in result.reranked] == [h.chunk.id for h in result.dense][:3]


def test_the_reranker_reads_the_question_and_the_heading_with_the_text() -> None:
    recording = Recording()
    result = retriever(reranker=recording).retrieve_detailed(QUESTION)
    ((query, passages),) = recording.seen
    assert query == QUESTION
    assert passages == [embedding_text(h.chunk) for h in result.dense]


def test_the_question_is_trimmed_before_it_is_used() -> None:
    recording = Recording()
    retriever(reranker=recording).retrieve(f"  {QUESTION}\n")
    assert recording.seen[0][0] == QUESTION


def test_context_k_may_not_exceed_search_k() -> None:
    with pytest.raises(ValueError, match="context_k"):
        Retriever(EMBEDDER, VectorStore(None), LexicalReranker(), search_k=3, context_k=5)


# --- the rerankers themselves -----------------------------------------------------------------


def test_lexical_reranker_scores_the_share_of_question_words_found() -> None:
    reranker = LexicalReranker()
    full, half, none = reranker.score(
        "mass limit", ["The mass limit is 2 kg", "The mass is 2 kg", "Radio licensing"]
    )
    assert (full, half, none) == (1.0, 0.5, 0.0)


def test_lexical_reranker_ignores_case_and_handles_nothing_to_score() -> None:
    reranker = LexicalReranker()
    assert reranker.score("MASS", ["the Mass"]) == [1.0]
    assert reranker.score("mass", []) == []
    assert reranker.score("!!!", ["anything"]) == [0.0]


def test_make_reranker_picks_by_name() -> None:
    root = Settings.from_env().root
    assert isinstance(make_reranker(Settings(root=root, reranker="lexical")), LexicalReranker)
    assert make_reranker(Settings(root=root, reranker="bge-reranker-v2-m3")).name == (
        "bge-reranker-v2-m3"
    )


def test_make_reranker_names_the_choices_when_it_does_not_know_one() -> None:
    settings = Settings(root=Settings.from_env().root, reranker="nope")
    with pytest.raises(ValueError, match=r"nope.*bge-reranker-v2-m3"):
        make_reranker(settings)


def test_the_cross_encoder_is_not_loaded_until_it_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)  # importing it now fails
    reranker = CrossEncoderReranker()  # so this must not import it
    assert reranker.score("question", []) == []  # and neither may scoring nothing
    with pytest.raises(RuntimeError, match="transformers"):
        reranker.score("question", ["a passage"])


def test_the_detailed_result_reports_how_long_each_stage_took() -> None:
    result = retriever().retrieve_detailed(QUESTION)
    assert set(result.timings) == {"embed", "search", "rerank"}
    assert all(seconds >= 0.0 for seconds in result.timings.values())


class _SlowEmbedder(HashingEmbedder):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        time.sleep(0.05)
        return super().embed(texts)


class _SlowReranker(LexicalReranker):
    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        time.sleep(0.05)
        return super().score(query, passages)


def test_a_chunk_is_found_by_its_id_in_the_index() -> None:
    retriever = Retriever(HashingEmbedder(), indexed_store(), LexicalReranker())
    first = retriever.retrieve_detailed(QUESTION).reranked[0].chunk
    assert retriever.get_chunk(first.id) == first
    assert retriever.get_chunk("nothing-has-this-id") is None


def test_each_stage_is_timed_on_its_own() -> None:
    slow = Retriever(_SlowEmbedder(), indexed_store(), _SlowReranker(), search_k=6, context_k=3)
    timings = slow.retrieve_detailed(QUESTION).timings
    assert timings["embed"] >= 0.05 and timings["rerank"] >= 0.05
    assert timings["search"] < 0.04  # the vector search is not charged for the stages around it
