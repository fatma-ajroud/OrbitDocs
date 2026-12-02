"""`doctor`: each thing the program needs, checked on its own, with the fix when it is missing."""

from pathlib import Path

import pytest

from conftest import MakePdf, PageSpec, built_project, make_project
from fakes import FakeLLM
from orbitdocs.doctor import Check, run_checks
from orbitdocs.generate.llm import LLMUnavailable, ModelNotPulled
from orbitdocs.settings import Settings
from orbitdocs.store import VectorStore


def settings_for(root: Path, **extra: str) -> Settings:
    return Settings.from_env(
        {
            "ORBITDOCS_ROOT": str(root),
            "ORBITDOCS_EMBEDDER": "hashing-256",
            "ORBITDOCS_RERANKER": "lexical",
            "ORBITDOCS_LLM_MODEL": "gemma3:4b",
            **extra,
        }
    )


def by_name(checks: list[Check]) -> dict[str, Check]:
    return {check.name: check for check in checks}


def test_everything_in_place_passes_every_check(tmp_path: Path, make_pdf: MakePdf) -> None:
    built_project(tmp_path, make_pdf)
    checks = run_checks(settings_for(tmp_path), FakeLLM(["ok"]))
    assert [check.name for check in checks] == [
        "PDFs in data/raw",
        "search index",
        "model server",
        "model available",
    ]
    assert all(check.ok and check.fix == "" for check in checks), checks
    assert by_name(checks)["PDFs in data/raw"].detail == "2 of 2 found"
    assert by_name(checks)["search index"].detail.startswith("2 chunks")


def test_missing_pdfs_are_named_with_where_to_put_them(tmp_path: Path, make_pdf: MakePdf) -> None:
    page = [PageSpec(paragraphs=["Some text."])]
    make_project(tmp_path, make_pdf, {"alpha": page, "beta": None})
    check = by_name(run_checks(settings_for(tmp_path), None))["PDFs in data/raw"]
    assert check.ok is False
    assert "data/raw" in check.fix and "beta.pdf" in check.fix and "alpha.pdf" not in check.fix
    assert check.detail == "1 of 2 found"


def test_a_missing_manifest_fails_that_check_and_the_others_still_run(tmp_path: Path) -> None:
    checks = by_name(run_checks(settings_for(tmp_path), None))
    assert checks["PDFs in data/raw"].ok is False
    assert "corpus.toml" in checks["PDFs in data/raw"].fix
    assert "search index" in checks


def test_no_index_says_to_build_and_does_not_create_one(tmp_path: Path, make_pdf: MakePdf) -> None:
    make_project(tmp_path, make_pdf, {"alpha": [PageSpec(paragraphs=["Some text."])]})
    settings = settings_for(tmp_path)
    check = by_name(run_checks(settings, None))["search index"]
    assert check.ok is False and "orbitdocs build" in check.fix
    assert not settings.index_dir.exists()


def test_an_index_from_another_embedder_says_to_rebuild(tmp_path: Path, make_pdf: MakePdf) -> None:
    built_project(tmp_path, make_pdf)
    check = by_name(run_checks(settings_for(tmp_path, ORBITDOCS_EMBEDDER="bge-m3"), None))[
        "search index"
    ]
    assert check.ok is False and "orbitdocs build" in check.fix
    assert "hashing-256" in check.detail  # which embedder built it, to compare with the setting


def test_an_index_in_use_by_another_process_is_reported(tmp_path: Path, make_pdf: MakePdf) -> None:
    built_project(tmp_path, make_pdf)
    settings = settings_for(tmp_path)
    other = VectorStore(settings.index_dir)  # for example `orbitdocs serve` running
    try:
        check = by_name(run_checks(settings, None))["search index"]
    finally:
        other.close()
    assert check.ok is False and "another orbitdocs process" in check.fix


def test_the_check_leaves_the_index_free_for_the_next_user(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    built_project(tmp_path, make_pdf)
    settings = settings_for(tmp_path)
    run_checks(settings, None)
    VectorStore(settings.index_dir).close()  # raises IndexLockedError if doctor kept it open


def test_the_index_is_closed_whatever_the_check_finds(
    tmp_path: Path, make_pdf: MakePdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    built_project(tmp_path, make_pdf)
    closed: list[bool] = []
    real_close = VectorStore.close

    def spy(self: VectorStore) -> None:
        closed.append(True)
        real_close(self)

    monkeypatch.setattr(VectorStore, "close", spy)
    run_checks(settings_for(tmp_path), None)  # compatible index
    run_checks(settings_for(tmp_path, ORBITDOCS_EMBEDDER="bge-m3"), None)  # another embedder's
    assert len(closed) == 2


def test_an_unknown_embedder_name_is_reported_not_raised(tmp_path: Path, make_pdf: MakePdf) -> None:
    built_project(tmp_path, make_pdf)
    check = by_name(run_checks(settings_for(tmp_path, ORBITDOCS_EMBEDDER="nope"), None))[
        "search index"
    ]
    assert check.ok is False and "nope" in check.fix


def test_a_model_server_that_is_down_says_to_start_it_and_to_pull_the_model(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    built_project(tmp_path, make_pdf)
    llm = FakeLLM([LLMUnavailable("cannot reach the model server at http://localhost:11434/v1")])
    checks = by_name(run_checks(settings_for(tmp_path), llm))
    assert checks["model server"].ok is False
    assert "ollama serve" in checks["model server"].fix
    assert "ollama pull gemma3:4b" in checks["model server"].fix
    assert checks["model available"].ok is False
    assert "not checked" in checks["model available"].detail


def test_a_model_that_is_not_pulled_is_told_apart_from_a_server_that_is_down(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    built_project(tmp_path, make_pdf)
    llm = FakeLLM([ModelNotPulled("the server has no model called 'gemma3:4b'")])
    checks = by_name(run_checks(settings_for(tmp_path), llm))
    assert checks["model server"].ok is True
    assert checks["model available"].ok is False
    assert checks["model available"].fix == "Run `ollama pull gemma3:4b`."


def test_without_a_model_client_the_model_is_not_checked(tmp_path: Path, make_pdf: MakePdf) -> None:
    built_project(tmp_path, make_pdf)
    names = [check.name for check in run_checks(settings_for(tmp_path), None)]
    assert names == ["PDFs in data/raw", "search index"]


def test_the_model_is_asked_something_short(tmp_path: Path, make_pdf: MakePdf) -> None:
    built_project(tmp_path, make_pdf)
    llm = FakeLLM(["ok"])
    run_checks(settings_for(tmp_path), llm)
    assert len(llm.calls) == 1 and llm.calls[0][1] is False
    assert sum(len(m["content"]) for m in llm.calls[0][0]) < 200
