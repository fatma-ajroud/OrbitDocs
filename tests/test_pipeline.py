"""The ask pipeline: retrieve, decide whether there is evidence, write, check.

The model is a `FakeLLM` (its replies are chosen by each test); the retriever is either the real
one over a few hand-written chunks with the stand-in embedder and reranker, or a fixed list.
"""

import json
from collections.abc import Callable, Collection
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import MakePdf, PageSpec, built_project, make_project
from fakes import FakeLLM
from orbitdocs import pipeline
from orbitdocs.embed import HashingEmbedder, embedding_text
from orbitdocs.generate.llm import LLMUnavailable, Usage
from orbitdocs.generate.prompt import ABSTAIN_FALLBACK, build_abstain_messages
from orbitdocs.pipeline import Answer, RAGService, Retrieving, build_service
from orbitdocs.retrieve import LexicalReranker, RetrievalResult, Retriever
from orbitdocs.settings import Settings
from orbitdocs.store import (
    IndexLockedError,
    IndexMeta,
    IndexMismatchError,
    VectorStore,
    fingerprint,
)
from orbitdocs.types import Chunk, DocumentSpec, Hit

EMBEDDER = HashingEmbedder()
DOCS = {
    "a": DocumentSpec(id="a", title="Guide A", short_title="Guide A", file="a.pdf"),
    "b": DocumentSpec(id="b", title="Manual B", short_title="Manual B", file="b.pdf"),
}
QUESTION = "What is the maximum mass of a 1U CubeSat?"
OFF_TOPIC = "What colour is a sourdough loaf?"


def chunk(id: str, doc_id: str, text: str, heading: str = "") -> Chunk:
    return Chunk(id, doc_id, 2, heading, "text", "en", text)


MASS = chunk("a-mass", "a", "The maximum mass of a 1U CubeSat is 2 kg.", "2.2 Mass")
CHUNKS = [
    MASS,
    chunk("a-rail", "a", "Rails shall be hard anodized aluminum with a smooth surface."),
    chunk("b-radio", "b", "Radio licensing is the responsibility of the developer."),
    chunk("b-test", "b", "Vibration testing follows the requirements of the launch provider."),
]


def reply(answer: str, abstain: bool = False) -> str:
    return json.dumps({"abstain": abstain, "answer": answer}, ensure_ascii=False)


def real_retriever() -> Retriever:
    store = VectorStore(None)
    store.recreate(EMBEDDER.dim)
    vectors = EMBEDDER.embed([embedding_text(c) for c in CHUNKS])
    store.index(CHUNKS, vectors, IndexMeta(EMBEDDER.name, EMBEDDER.dim, fingerprint(CHUNKS), 4))
    return Retriever(EMBEDDER, store, LexicalReranker(), search_k=4, context_k=3)


class FixedRetriever:
    """Returns the same hits whatever is asked, and remembers what it was asked."""

    def __init__(self, hits: list[Hit]) -> None:
        self.hits = hits
        self.calls: list[tuple[str, Collection[str] | None]] = []

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        return next((hit.chunk for hit in self.hits if hit.chunk.id == chunk_id), None)

    def retrieve_detailed(
        self, question: str, doc_ids: Collection[str] | None = None
    ) -> RetrievalResult:
        self.calls.append((question, doc_ids))
        timings = {"embed": 0.0, "search": 0.0, "rerank": 0.0}
        return RetrievalResult(self.hits, self.hits, timings)


def service(
    llm: FakeLLM,
    retriever: Retrieving | None = None,
    evidence_floor: float = 0.5,
    context_tokens: int = 4096,
    close: Callable[[], None] | None = None,
) -> RAGService:
    return RAGService(
        retriever or real_retriever(),
        llm,
        DOCS,
        evidence_floor=evidence_floor,
        context_tokens=context_tokens,
        close=close,
    )


def fixed(*chunks: Chunk, score: float = 0.9) -> FixedRetriever:
    return FixedRetriever([Hit(c, score) for c in chunks])


# --- the three outcomes ------------------------------------------------------------------------


def test_a_question_the_passages_answer_gets_a_cited_answer() -> None:
    llm = FakeLLM([reply("The maximum mass of a 1U CubeSat is 2 kg [C1].")])
    answer = service(llm).ask(QUESTION)
    assert (answer.abstained, answer.search_only, answer.warnings) == (False, False, [])
    assert answer.text == "The maximum mass of a 1U CubeSat is 2 kg [C1]."
    assert [(c.marker, c.chunk.id) for c in answer.citations] == [("C1", "a-mass")]
    assert answer.hits[0].chunk.id == "a-mass"
    assert len(llm.calls) == 1 and llm.calls[0][1] is True  # one call, asked for JSON


def test_below_the_evidence_floor_the_model_is_asked_only_for_a_short_refusal() -> None:
    llm = FakeLLM(["Les documents ne contiennent pas la réponse."])
    answer = service(llm).ask(OFF_TOPIC)
    assert answer.abstained is True and answer.search_only is False
    assert answer.text == "Les documents ne contiennent pas la réponse."
    assert answer.citations == [] and answer.warnings == []
    assert len(answer.hits) == 3  # the closest passages are still there to look at
    assert llm.calls == [(build_abstain_messages(OFF_TOPIC), False)]


def test_a_refusal_that_cannot_be_written_falls_back_to_the_fixed_sentence() -> None:
    answer = service(FakeLLM([LLMUnavailable("down")])).ask(OFF_TOPIC)
    assert (answer.abstained, answer.text) == (True, ABSTAIN_FALLBACK)
    assert answer.warnings == ["model_unavailable"]
    assert len(answer.hits) == 3


def test_a_blank_refusal_falls_back_to_the_fixed_sentence() -> None:
    answer = service(FakeLLM(["   "])).ask(OFF_TOPIC)
    assert (answer.abstained, answer.text, answer.warnings) == (True, ABSTAIN_FALLBACK, [])


def test_no_passages_at_all_is_a_refusal_with_no_hits() -> None:
    llm = FakeLLM(["Not in the documents."])
    answer = service(llm, FixedRetriever([])).ask(QUESTION)
    assert (answer.abstained, answer.hits, answer.text) == (True, [], "Not in the documents.")
    assert len(llm.calls) == 1


def test_the_floor_is_inclusive() -> None:
    llm = FakeLLM([reply("Up to 2 kg [C1].")])
    answer = service(llm, fixed(MASS, score=0.5)).ask(QUESTION)
    assert answer.abstained is False


def test_when_the_model_refuses_its_own_sentence_is_the_answer() -> None:
    llm = FakeLLM([reply("The passages give no mass for a 3U CubeSat.", abstain=True)])
    answer = service(llm).ask(QUESTION)
    assert answer.abstained is True and answer.search_only is False
    assert answer.text == "The passages give no mass for a 3U CubeSat."
    assert answer.citations == [] and len(answer.hits) == 3


def test_a_model_refusal_still_carries_the_window_warning() -> None:
    llm = FakeLLM([reply("Not in the passages.", abstain=True)])
    llm.last_usage = Usage(prompt_tokens=4000, completion_tokens=10)
    answer = service(llm, fixed(MASS), context_tokens=4096).ask(QUESTION)
    assert answer.abstained is True and "prompt_near_window_limit" in answer.warnings


def test_a_model_refusal_with_no_words_uses_the_fixed_sentence() -> None:
    answer = service(FakeLLM([reply("", abstain=True)])).ask(QUESTION)
    assert (answer.abstained, answer.text) == (True, ABSTAIN_FALLBACK)


@pytest.mark.parametrize("text", ["abstain", "auton", "No."])
def test_a_model_refusal_too_short_to_be_a_sentence_uses_the_fixed_sentence(text: str) -> None:
    # A small model sometimes puts one stray word in the reply; that is not a message to show.
    answer = service(FakeLLM([reply(text, abstain=True)])).ask(QUESTION)
    assert (answer.abstained, answer.text) == (True, ABSTAIN_FALLBACK)


def test_a_refusal_written_below_the_floor_that_is_too_short_uses_the_fixed_sentence() -> None:
    answer = service(FakeLLM(["auton"])).ask(OFF_TOPIC)
    assert (answer.abstained, answer.text) == (True, ABSTAIN_FALLBACK)


# --- when the model cannot help ----------------------------------------------------------------


def test_with_the_model_down_the_passages_are_returned_without_an_answer() -> None:
    answer = service(FakeLLM([LLMUnavailable("down")])).ask(QUESTION)
    assert (answer.search_only, answer.abstained, answer.text) == (True, False, "")
    assert answer.warnings == ["model_unavailable"]
    assert answer.citations == [] and len(answer.hits) == 3


def test_two_unreadable_replies_give_search_only_with_a_bad_reply_warning() -> None:
    llm = FakeLLM(["nope", "still nope"])
    answer = service(llm).ask(QUESTION)
    assert (answer.search_only, answer.text) == (True, "")
    assert answer.warnings == ["bad_reply"]
    assert len(llm.calls) == 2


# --- checks and citations ----------------------------------------------------------------------


def test_a_failed_check_keeps_the_answer_and_lists_the_warning() -> None:
    answer = service(FakeLLM([reply("The mass is 7 kg [C1].")])).ask(QUESTION)
    assert answer.text == "The mass is 7 kg [C1]."
    assert answer.warnings == ["number_not_in_sources:7"]
    assert answer.search_only is False and answer.abstained is False


def test_citations_follow_the_order_of_first_use_in_the_answer() -> None:
    hits = fixed(MASS, CHUNKS[2])
    answer = service(
        FakeLLM([reply("Radio is licensed by the developer [C2]. Mass is 2 kg [C1].")]), hits
    ).ask(QUESTION)
    assert [(c.marker, c.chunk.id) for c in answer.citations] == [
        ("C2", "b-radio"),
        ("C1", "a-mass"),
    ]


def test_a_marker_that_was_not_supplied_is_flagged_and_gets_no_citation() -> None:
    answer = service(FakeLLM([reply("Up to 2 kg [C9].")]), fixed(MASS)).ask(QUESTION)
    assert answer.citations == []
    assert answer.warnings == ["unknown_marker:C9"]


def test_a_marker_numbered_zero_is_flagged_and_gets_no_citation() -> None:
    answer = service(FakeLLM([reply("Up to 2 kg [C0].")]), fixed(MASS)).ask(QUESTION)
    assert answer.citations == []
    assert answer.warnings == ["unknown_marker:C0"]


def test_markers_count_only_the_passages_that_fitted_the_models_window() -> None:
    big = [chunk(f"c{n}", "a", "x" * 1400) for n in range(1, 6)]
    llm = FakeLLM([reply("Up to 2 kg [C3].")])
    answer = service(llm, fixed(*big), context_tokens=2048).ask(QUESTION)
    sent = llm.calls[0][0][1]["content"]
    assert "[C1]" in sent and "[C3]" not in sent  # only the best passage fitted
    assert len(answer.hits) == 5  # the person still gets all five to look at
    assert answer.citations == [] and "unknown_marker:C3" in answer.warnings


@pytest.mark.parametrize(("used", "warned"), [(3496, False), (3497, True)])
def test_a_prompt_that_leaves_no_room_for_the_answer_is_flagged(used: int, warned: bool) -> None:
    llm = FakeLLM([reply("Up to 2 kg [C1].")])
    llm.last_usage = Usage(prompt_tokens=used, completion_tokens=40)
    answer = service(llm, fixed(MASS), context_tokens=4096).ask(QUESTION)
    assert ("prompt_near_window_limit" in answer.warnings) is warned


def test_the_answer_records_how_big_the_prompt_was() -> None:
    llm = FakeLLM([reply("Up to 2 kg [C1].")])
    llm.last_usage = Usage(prompt_tokens=900, completion_tokens=12)
    answer = service(llm, fixed(MASS)).ask(QUESTION)
    assert answer.prompt_tokens == 900
    assert answer.prompt_chars == sum(len(m["content"]) for m in llm.calls[0][0])


def test_a_refusal_has_no_prompt_size() -> None:
    answer = service(FakeLLM(["Not in the documents."])).ask(OFF_TOPIC)
    assert (answer.prompt_chars, answer.prompt_tokens) == (0, None)


def test_the_model_stage_is_timed_from_the_moment_the_answer_is_asked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter([100.0, 100.25])
    clock = SimpleNamespace(perf_counter=lambda: next(ticks))
    monkeypatch.setattr(pipeline, "time", clock)
    answer = service(FakeLLM([reply("Up to 2 kg [C1].")]), fixed(MASS)).ask(QUESTION)
    assert answer.timings["model"] == 0.25


def test_timings_name_each_stage() -> None:
    answer = service(FakeLLM([reply("Up to 2 kg [C1].")])).ask(QUESTION)
    assert set(answer.timings) == {"embed", "search", "rerank", "model"}
    refused = service(FakeLLM(["Not in the documents."])).ask(OFF_TOPIC)
    assert set(refused.timings) == {"embed", "search", "rerank", "model"}


# --- the question and the documents filter -----------------------------------------------------

QUESTIONS = {
    "en": (QUESTION, "The maximum mass of a 1U CubeSat is 2 kg [C1]."),
    "fr": (
        "Quelle est la masse maximale d'un CubeSat 1U ?",
        "La masse maximale d'un CubeSat 1U est de 2 kg [C1].",
    ),
    "es": (
        "¿Cuál es la masa máxima de un CubeSat 1U?",
        "La masa máxima de un CubeSat 1U es de 2 kg [C1].",
    ),
    "de": (
        "Wie groß ist die maximale Masse eines 1U-CubeSats?",
        "Die maximale Masse eines 1U-CubeSats beträgt 2 kg [C1].",
    ),
}


@pytest.mark.parametrize("language", QUESTIONS)
def test_the_question_reaches_the_model_unchanged_and_the_answer_comes_back_intact(
    language: str,
) -> None:
    question, written = QUESTIONS[language]
    llm = FakeLLM([reply(written)])
    answer = service(llm, fixed(MASS)).ask(f"  {question}\n")
    assert llm.calls[0][0][1]["content"].endswith(f"Question: {question}")
    assert answer.text == written
    assert answer.warnings == []


@pytest.mark.parametrize("question", ["", "   \n\t", "x" * 2001])
def test_an_empty_or_oversized_question_is_refused_before_anything_runs(question: str) -> None:
    llm, retriever = FakeLLM([]), fixed(MASS)
    with pytest.raises(ValueError, match="question"):
        service(llm, retriever).ask(question)
    with pytest.raises(ValueError, match="question"):
        service(llm, retriever).search(question)
    assert llm.calls == [] and retriever.calls == []


def test_a_question_of_exactly_the_longest_allowed_length_is_accepted() -> None:
    retriever = fixed(MASS)
    service(FakeLLM([reply("Up to 2 kg [C1].")]), retriever).ask("x" * 2000)
    assert len(retriever.calls) == 1


def test_an_unknown_document_id_is_refused_and_named() -> None:
    llm, retriever = FakeLLM([]), fixed(MASS)
    with pytest.raises(ValueError, match="'nope'"):
        service(llm, retriever).ask(QUESTION, ["a", "nope"])
    assert llm.calls == [] and retriever.calls == []


def test_the_document_filter_reaches_the_retriever_and_an_empty_one_means_all() -> None:
    retriever = fixed(MASS)
    svc = service(FakeLLM([reply("Up to 2 kg [C1]."), reply("Up to 2 kg [C1].")]), retriever)
    svc.ask(QUESTION, ["a"])
    svc.ask(QUESTION, [])
    assert [calls[1] for calls in retriever.calls] == [["a"], None]


def test_search_returns_the_passages_and_never_calls_the_model() -> None:
    llm = FakeLLM([])
    hits = service(llm).search(QUESTION)
    assert hits[0].chunk.id == "a-mass" and len(hits) == 3
    assert llm.calls == []


def test_a_passage_can_be_looked_up_by_its_id() -> None:
    svc = service(FakeLLM([]))
    assert svc.get_chunk("a-mass") == MASS
    assert svc.get_chunk("no-such-passage") is None


def test_close_runs_the_closer_given_to_the_service() -> None:
    closed: list[str] = []
    svc = service(FakeLLM([]), close=lambda: closed.append("closed"))
    svc.close()
    assert closed == ["closed"]
    service(FakeLLM([])).close()  # nothing to close is fine


def test_an_answer_can_be_built_by_hand_for_other_layers() -> None:
    answer = Answer("t", False, False, [], [], [])
    assert answer.timings == {}


# --- build_service -----------------------------------------------------------------------------


def settings_for(root: Path, **extra: str) -> Settings:
    env = {
        "ORBITDOCS_ROOT": str(root),
        "ORBITDOCS_EMBEDDER": "hashing-256",
        "ORBITDOCS_RERANKER": "lexical",
        **extra,
    }
    return Settings.from_env(env)


def test_the_service_built_from_settings_searches_the_real_index(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    built_project(tmp_path, make_pdf)
    svc = build_service(settings_for(tmp_path))
    try:
        hits = svc.search("maximum mass of a 1U CubeSat")
        assert hits and hits[0].chunk.doc_id == "alpha"
        with pytest.raises(ValueError, match="gamma"):
            svc.ask("mass", ["gamma"])
    finally:
        svc.close()


def test_the_service_can_be_built_again_after_it_was_closed(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    built_project(tmp_path, make_pdf)
    for _ in range(2):  # the index folder allows one open client at a time
        build_service(settings_for(tmp_path)).close()


def test_without_an_index_the_service_says_to_build_one_and_creates_none(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    make_project(tmp_path, make_pdf, {"alpha": [PageSpec(paragraphs=["Some text."])]})
    settings = settings_for(tmp_path)
    with pytest.raises(IndexMismatchError, match="orbitdocs build"):
        build_service(settings)
    assert not settings.index_dir.exists()  # looking must not create an empty index


def test_an_index_from_another_embedder_is_refused_at_once_and_left_closed(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    built_project(tmp_path, make_pdf)
    with pytest.raises(IndexMismatchError, match="orbitdocs build"):
        build_service(settings_for(tmp_path, ORBITDOCS_EMBEDDER="bge-m3"))
    build_service(settings_for(tmp_path)).close()  # the failed attempt did not keep the folder


def test_a_built_service_holds_the_index_until_it_is_closed(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    built_project(tmp_path, make_pdf)
    settings = settings_for(tmp_path)
    svc = build_service(settings)
    with pytest.raises(IndexLockedError):
        VectorStore(settings.index_dir)  # only one process can hold the folder open
    svc.close()
    VectorStore(settings.index_dir).close()


def test_a_service_that_cannot_be_built_closes_the_index_it_opened(
    tmp_path: Path, make_pdf: MakePdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    built_project(tmp_path, make_pdf)
    closed: list[bool] = []
    real_close = VectorStore.close

    def spy(self: VectorStore) -> None:
        closed.append(True)
        real_close(self)

    monkeypatch.setattr(VectorStore, "close", spy)
    with pytest.raises(IndexMismatchError):
        build_service(settings_for(tmp_path, ORBITDOCS_EMBEDDER="bge-m3"))
    assert closed


def test_the_service_passes_the_settings_on(tmp_path: Path, make_pdf: MakePdf) -> None:
    built_project(tmp_path, make_pdf)
    settings = settings_for(
        tmp_path,
        ORBITDOCS_EVIDENCE_FLOOR="0.9",
        ORBITDOCS_LLM_CONTEXT_TOKENS="3000",
        ORBITDOCS_MAX_QUESTION_CHARS="20",
        ORBITDOCS_SEARCH_K="2",
        ORBITDOCS_CONTEXT_K="1",
    )
    svc = build_service(settings)
    try:
        assert svc.evidence_floor == 0.9
        assert svc.context_tokens == 3000
        assert svc.max_question_chars == 20
        assert len(svc.search("maximum mass")) == 1  # context_k, out of the two found
    finally:
        svc.close()
