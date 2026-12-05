"""The `ask` and `doctor` commands, and the timing lines of `search`.

The model is a small real HTTP server on this computer (`server`), so `ask` talks to it the way it
talks to Ollama. Retrieval uses the stand-in embedder and reranker over two tiny PDFs.
"""

import json
from pathlib import Path

import pytest

from conftest import MakePdf, built_project, invoke
from fakes import FakeModelServer, completion
from orbitdocs.cli import describe_warning, format_answer, format_timings
from orbitdocs.pipeline import Answer, Citation, RAGService
from orbitdocs.store import VectorStore
from orbitdocs.types import Chunk, Hit

QUESTION = "What is the maximum mass of a 1U CubeSat?"
OFF_TOPIC = "sourdough bread recipe"


def answering(server: FakeModelServer, text: str, abstain: bool = False) -> dict[str, str]:
    """Make the server reply with a JSON answer; returns the settings that point `ask` at it."""
    server.payload = completion(json.dumps({"abstain": abstain, "answer": text}))
    return {"ORBITDOCS_LLM_BASE_URL": server.base_url}


def nothing_listening() -> dict[str, str]:
    probe = FakeModelServer()
    url = probe.base_url
    probe.server_close()
    return {"ORBITDOCS_LLM_BASE_URL": url}


# --- ask ---------------------------------------------------------------------------------------


def test_ask_prints_the_answer_its_sources_and_the_times(
    tmp_path: Path, make_pdf: MakePdf, server: FakeModelServer
) -> None:
    built_project(tmp_path, make_pdf)
    env = answering(server, "The maximum mass of a 1U CubeSat is 2 kg [C1].")
    outcome = invoke(tmp_path, "ask", QUESTION, env=env)
    assert outcome.exit_code == 0, outcome.output
    assert "The maximum mass of a 1U CubeSat is 2 kg [C1]." in outcome.output
    assert "Sources" in outcome.output and "[C1] Alpha Guide, p. 1" in outcome.output
    assert "Check against the sources" not in outcome.output
    assert "time: embed" in outcome.stderr and "model" in outcome.stderr
    assert "time:" not in outcome.stdout  # the answer can be piped without the timings
    sent = server.requests[0][1]["messages"][1]["content"]
    assert "<passages>" in sent and sent.endswith(f"Question: {QUESTION}")


def test_ask_lists_what_the_checks_found_in_plain_words(
    tmp_path: Path, make_pdf: MakePdf, server: FakeModelServer
) -> None:
    built_project(tmp_path, make_pdf)
    env = answering(server, "The maximum mass is 7 kg [C1].")
    outcome = invoke(tmp_path, "ask", QUESTION, env=env)
    assert outcome.exit_code == 0, outcome.output
    assert "Check against the sources" in outcome.output
    assert "the number 7 does not appear in the passages it cites" in outcome.output


def test_ask_with_no_evidence_prints_the_models_refusal_and_the_closest_passages(
    tmp_path: Path, make_pdf: MakePdf, server: FakeModelServer
) -> None:
    built_project(tmp_path, make_pdf)
    server.payload = completion("The documents do not mention bread.")
    env = {"ORBITDOCS_LLM_BASE_URL": server.base_url}
    outcome = invoke(tmp_path, "ask", OFF_TOPIC, env=env)
    assert outcome.exit_code == 0, outcome.output
    assert "The documents do not mention bread." in outcome.output
    assert "Closest passages (not an answer)" in outcome.output
    assert "Sources" not in outcome.output


def test_ask_with_the_model_down_still_shows_the_passages_and_says_why(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    built_project(tmp_path, make_pdf)
    outcome = invoke(tmp_path, "ask", QUESTION, env=nothing_listening())
    assert outcome.exit_code == 0, outcome.output
    assert "No answer was written" in outcome.output
    assert "orbitdocs doctor" in outcome.output
    assert "Alpha Guide, p. 1" in outcome.output


def test_ask_uses_the_configured_model_name(
    tmp_path: Path, make_pdf: MakePdf, server: FakeModelServer
) -> None:
    built_project(tmp_path, make_pdf)
    env = {**answering(server, "Up to 2 kg [C1]."), "ORBITDOCS_LLM_MODEL": "tiny:1b"}
    assert invoke(tmp_path, "ask", QUESTION, env=env).exit_code == 0
    assert server.requests[0][1]["model"] == "tiny:1b"


def test_ask_gives_up_on_a_slow_model_after_the_configured_number_of_seconds(
    tmp_path: Path, make_pdf: MakePdf, server: FakeModelServer
) -> None:
    built_project(tmp_path, make_pdf)
    env = {**answering(server, "Up to 2 kg [C1]."), "ORBITDOCS_LLM_TIMEOUT_S": "0.2"}
    server.delay = 0.8
    outcome = invoke(tmp_path, "ask", QUESTION, env=env)
    assert outcome.exit_code == 0, outcome.output
    assert "No answer was written" in outcome.output


def test_ask_limits_the_search_to_the_chosen_document(
    tmp_path: Path, make_pdf: MakePdf, server: FakeModelServer
) -> None:
    built_project(tmp_path, make_pdf)
    env = answering(server, "Licensing is the developer's job [C1].")
    outcome = invoke(tmp_path, "ask", "radio licensing", "--doc", "beta", env=env)
    assert outcome.exit_code == 0, outcome.output
    sent = server.requests[0][1]["messages"][1]["content"]
    assert "Beta Manual" in sent and "Alpha Guide" not in sent


@pytest.mark.parametrize(
    ("args", "needle"),
    [
        (["  "], "empty"),
        (["mass", "--doc", "nope"], "nope"),
        (["x" * 2001], "2001"),
    ],
)
def test_ask_refuses_a_bad_question_or_document_as_a_usage_error(
    tmp_path: Path, make_pdf: MakePdf, args: list[str], needle: str
) -> None:
    built_project(tmp_path, make_pdf)
    outcome = invoke(tmp_path, "ask", *args)
    assert outcome.exit_code == 2
    assert needle in outcome.output


def test_ask_without_an_index_says_to_build_one(tmp_path: Path, make_pdf: MakePdf) -> None:
    built_project(tmp_path, make_pdf)
    outcome = invoke(tmp_path, "ask", QUESTION, embedder="bge-m3")
    assert outcome.exit_code == 1
    assert "orbitdocs build" in outcome.output  # the index was built by another embedder


def test_ask_without_a_manifest_is_an_error(tmp_path: Path) -> None:
    outcome = invoke(tmp_path, "ask", QUESTION)
    assert outcome.exit_code == 1
    assert "corpus.toml" in outcome.output


def test_ask_with_the_index_in_use_elsewhere_says_so(tmp_path: Path, make_pdf: MakePdf) -> None:
    built_project(tmp_path, make_pdf)
    other = VectorStore(tmp_path / "data" / "index")
    try:
        outcome = invoke(tmp_path, "ask", QUESTION)
    finally:
        other.close()
    assert outcome.exit_code == 1
    assert "another orbitdocs process" in outcome.output


def test_ask_without_a_question_is_a_usage_error_before_anything_is_loaded(
    tmp_path: Path,
) -> None:
    outcome = invoke(tmp_path, "ask", " ")  # no manifest here: loading would fail differently
    assert outcome.exit_code == 2
    assert "empty" in outcome.output


def test_ask_reports_a_failure_inside_a_model_library_and_still_lets_go_of_the_index(
    tmp_path: Path, make_pdf: MakePdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    built_project(tmp_path, make_pdf)
    closed: list[bool] = []
    real_close = RAGService.close

    def boom(self: RAGService, question: str, doc_ids: list[str] | None = None) -> Answer:
        raise RuntimeError("the embedding library is not installed")

    def spy(self: RAGService) -> None:
        closed.append(True)
        real_close(self)

    monkeypatch.setattr(RAGService, "ask", boom)
    monkeypatch.setattr(RAGService, "close", spy)
    outcome = invoke(tmp_path, "ask", QUESTION)
    assert outcome.exit_code == 1
    assert "not installed" in outcome.output
    assert closed == [True]


def test_ask_lets_go_of_the_index_when_the_question_is_refused(
    tmp_path: Path, make_pdf: MakePdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    built_project(tmp_path, make_pdf)
    closed: list[bool] = []
    real_close = RAGService.close

    def spy(self: RAGService) -> None:
        closed.append(True)
        real_close(self)

    monkeypatch.setattr(RAGService, "close", spy)
    assert invoke(tmp_path, "ask", "x" * 2001).exit_code == 2
    assert closed == [True]


def test_ask_leaves_the_index_free_when_it_is_done(
    tmp_path: Path, make_pdf: MakePdf, server: FakeModelServer
) -> None:
    built_project(tmp_path, make_pdf)
    env = answering(server, "Up to 2 kg [C1].")
    assert invoke(tmp_path, "ask", QUESTION, env=env).exit_code == 0
    VectorStore(tmp_path / "data" / "index").close()  # raises if `ask` kept it open


def test_ask_with_an_unknown_embedder_is_a_usage_error(tmp_path: Path, make_pdf: MakePdf) -> None:
    built_project(tmp_path, make_pdf)
    outcome = invoke(tmp_path, "ask", QUESTION, embedder="nope")
    assert outcome.exit_code == 2
    assert "nope" in outcome.output


# --- doctor ------------------------------------------------------------------------------------


def test_doctor_lists_every_check_and_exits_zero_when_all_pass(
    tmp_path: Path, make_pdf: MakePdf, server: FakeModelServer
) -> None:
    built_project(tmp_path, make_pdf)
    server.payload = completion("ok")
    outcome = invoke(tmp_path, "doctor", env={"ORBITDOCS_LLM_BASE_URL": server.base_url})
    assert outcome.exit_code == 0, outcome.output
    for name in ("PDFs in data/raw", "search index", "model server", "model available"):
        assert name in outcome.output
    assert "FAIL" not in outcome.output
    assert "fix:" not in outcome.output  # nothing to fix, so nothing to say
    assert server.requests[0][1]["max_tokens"] == 8  # one short word is enough to ask for


def test_doctor_does_not_wait_longer_than_the_configured_timeout(
    tmp_path: Path, make_pdf: MakePdf, server: FakeModelServer
) -> None:
    built_project(tmp_path, make_pdf)
    server.payload = completion("ok")
    server.delay = 0.8
    env = {"ORBITDOCS_LLM_BASE_URL": server.base_url, "ORBITDOCS_LLM_TIMEOUT_S": "0.2"}
    outcome = invoke(tmp_path, "doctor", env=env)
    assert outcome.exit_code == 1
    assert "[FAIL] model server" in outcome.output


def test_doctor_prints_the_fix_for_each_failure_and_exits_one(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    built_project(tmp_path, make_pdf)
    outcome = invoke(tmp_path, "doctor", env=nothing_listening())
    assert outcome.exit_code == 1
    assert "[FAIL] model server" in outcome.output
    assert "fix: Start Ollama" in outcome.output and "ollama serve" in outcome.output
    assert "[ ok ] search index" in outcome.output  # the others are still reported


# --- search timings ----------------------------------------------------------------------------


def test_search_prints_how_long_each_stage_took(tmp_path: Path, make_pdf: MakePdf) -> None:
    built_project(tmp_path, make_pdf)
    outcome = invoke(tmp_path, "search", QUESTION)
    assert outcome.exit_code == 0, outcome.output
    assert "time: embed" in outcome.stderr and "rerank" in outcome.stderr
    assert "time:" not in outcome.stdout and "run 1" not in outcome.output


def test_search_can_repeat_to_separate_loading_from_searching(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    built_project(tmp_path, make_pdf)
    outcome = invoke(tmp_path, "search", QUESTION, "--repeat", "3")
    assert outcome.exit_code == 0, outcome.output
    assert [line[:5] for line in outcome.stderr.splitlines() if line.startswith("run ")] == [
        "run 1",
        "run 2",
        "run 3",
    ]
    assert "run " not in outcome.stdout and "time:" not in outcome.output
    assert outcome.stdout.splitlines()[0].startswith("rank")  # the table is printed once
    two = invoke(tmp_path, "search", QUESTION, "--repeat", "2")
    assert "run 2:" in two.stderr and "time:" not in two.output
    assert invoke(tmp_path, "search", QUESTION, "--repeat", "0").exit_code == 2


# --- formatting --------------------------------------------------------------------------------

TITLES = {"alpha": "Alpha Guide"}
CHUNK = Chunk("alpha-1", "alpha", 4, "", "text", "en", "The mass is 2 kg.")


def test_each_warning_code_has_words_of_its_own() -> None:
    assert describe_warning("unknown_marker:C9") == (
        "the answer cites [C9], but no such passage was given to the model"
    )
    assert "Up to" in describe_warning("uncited_sentence:Up to 2 kg")
    assert "7" in describe_warning("number_not_in_sources:7")
    assert "ollama" in describe_warning("model_unavailable").lower()
    assert "ORBITDOCS_LLM_CONTEXT_TOKENS" in describe_warning("prompt_near_window_limit")
    assert describe_warning("something_new:x") == "something_new:x"


def test_timings_are_listed_in_stage_order_and_nothing_is_invented() -> None:
    line = format_timings({"model": 41.0, "embed": 1.25, "rerank": 8.0, "search": 0.0})
    assert line == "time: embed 1.2 s, search 0.0 s, rerank 8.0 s, model 41.0 s"
    assert format_timings({"embed": 0.5}) == "time: embed 0.5 s"
    assert format_timings({}) == ""


def test_prompt_size_is_shown_with_characters_per_token_when_known() -> None:
    plain = Answer("t", False, False, [], [], [])
    sized = Answer("t", False, False, [], [], [], prompt_chars=6300, prompt_tokens=3000)
    assert format_timings({"model": 1.0}, plain) == "time: model 1.0 s"
    assert format_timings({"model": 1.0}, sized) == (
        "time: model 1.0 s; prompt: 3000 tokens, 6300 characters (2.10 characters per token)"
    )


def test_an_answer_is_followed_by_its_sources_with_page_numbers() -> None:
    answer = Answer(
        "It is 2 kg [C1].", False, False, [], [Citation("C1", CHUNK)], [Hit(CHUNK, 0.9)]
    )
    text = format_answer(answer, TITLES)
    assert text.startswith("It is 2 kg [C1].")
    assert "Sources" in text and "[C1] Alpha Guide, p. 4" in text


def test_a_refusal_shows_the_closest_passages_with_their_scores() -> None:
    refused = Answer("Not in the documents.", True, False, [], [], [Hit(CHUNK, 0.28)])
    text = format_answer(refused, TITLES)
    assert text.startswith("Not in the documents.")
    assert "Closest passages (not an answer)" in text
    assert "1. Alpha Guide, p. 4  (score 0.28)  The mass is 2 kg." in text


def test_the_not_covered_marker_is_not_shown_in_the_terminal() -> None:
    covered = Answer("It is 2 kg [C1]. The rest is not covered [NONE].", False, False, [], [], [])
    assert format_answer(covered, TITLES) == "It is 2 kg [C1]. The rest is not covered."
    refused = Answer("The passages do not answer this question [NONE].", True, False, [], [], [])
    assert format_answer(refused, TITLES) == "The passages do not answer this question."


def test_an_answer_with_no_citations_has_no_sources_heading() -> None:
    answer = Answer("It is 2 kg.", False, False, [], [], [Hit(CHUNK, 0.9)])
    assert format_answer(answer, TITLES) == "It is 2 kg."


def test_a_refusal_with_no_passages_shows_no_passage_list() -> None:
    refused = Answer("Not in the documents.", True, False, [], [], [])
    assert format_answer(refused, TITLES) == "Not in the documents."


def test_notes_that_are_not_about_the_sources_get_their_own_heading() -> None:
    answer = Answer("Not in the documents.", True, False, ["model_unavailable"], [], [])
    text = format_answer(answer, TITLES)
    assert "Notes:" in text and "Check against the sources" not in text


def test_search_only_says_why_no_answer_was_written() -> None:
    down = Answer("", False, True, ["model_unavailable"], [], [Hit(CHUNK, 0.9)])
    text = format_answer(down, TITLES)
    assert text.startswith("No answer was written")
    assert "Closest passages" in text and "Alpha Guide, p. 4" in text
    nameless = Answer("", False, True, [], [], [])
    assert format_answer(nameless, TITLES) == "No answer was written: the model failed."
    unreadable = Answer("", False, True, ["bad_reply"], [], [Hit(CHUNK, 0.9)])
    assert "could not be read" in format_answer(unreadable, TITLES)


# --- settings ----------------------------------------------------------------------------------


@pytest.mark.parametrize("command", [["build"], ["search", "mass"], ["ask", "mass"], ["doctor"]])
def test_a_setting_that_cannot_be_used_is_a_usage_error_naming_it(
    tmp_path: Path, make_pdf: MakePdf, command: list[str]
) -> None:
    built_project(tmp_path, make_pdf)
    outcome = invoke(tmp_path, *command, env={"ORBITDOCS_SEARCH_K": "many"})
    assert outcome.exit_code == 2
    assert "ORBITDOCS_SEARCH_K" in outcome.output
