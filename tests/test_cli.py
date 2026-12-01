"""The command line: `orbitdocs build`."""

import json
from pathlib import Path

from typer.testing import CliRunner

from conftest import PARAGRAPH, MakePdf, PageSpec, make_project
from orbitdocs.cli import app

runner = CliRunner()


def invoke(root: Path, *args: str):  # noqa: ANN201
    return runner.invoke(app, list(args), env={"ORBITDOCS_ROOT": str(root)})


def test_build_skip_index_prints_the_table_and_writes_the_report(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    make_project(tmp_path, make_pdf, {"alpha": [PageSpec(paragraphs=[PARAGRAPH])]})
    outcome = invoke(tmp_path, "build", "--skip-index")
    assert outcome.exit_code == 0, outcome.output
    assert "alpha" in outcome.output
    report = json.loads((tmp_path / "data" / "processed" / "ingest_report.json").read_text("utf-8"))
    assert report["documents"][0]["doc_id"] == "alpha"
    assert report["documents"][0]["chunks"] == 1


def test_a_failed_document_makes_the_build_exit_with_an_error(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    make_project(
        tmp_path, make_pdf, {"good": [PageSpec(paragraphs=[PARAGRAPH])], "bad": "not a PDF"}
    )
    outcome = invoke(tmp_path, "build", "--skip-index")
    assert outcome.exit_code == 1
    assert "bad.pdf" in outcome.output
    # The report is still written, so the failure can be read afterwards.
    assert (tmp_path / "data" / "processed" / "ingest_report.json").exists()


def test_only_is_refused_without_skip_index(tmp_path: Path, make_pdf: MakePdf) -> None:
    make_project(tmp_path, make_pdf, {"alpha": [PageSpec(paragraphs=[PARAGRAPH])]})
    outcome = invoke(tmp_path, "build", "--only", "alpha")
    assert outcome.exit_code == 2
    assert "--skip-index" in outcome.output


def test_only_works_with_skip_index(tmp_path: Path, make_pdf: MakePdf) -> None:
    make_project(
        tmp_path,
        make_pdf,
        {"a": [PageSpec(paragraphs=["Alpha text."])], "b": [PageSpec(paragraphs=["Beta text."])]},
    )
    outcome = invoke(tmp_path, "build", "--skip-index", "--only", "b")
    assert outcome.exit_code == 0, outcome.output
    report = json.loads((tmp_path / "data" / "processed" / "ingest_report.json").read_text("utf-8"))
    assert [d["doc_id"] for d in report["documents"]] == ["b"]


def test_an_unknown_document_id_is_a_usage_error(tmp_path: Path, make_pdf: MakePdf) -> None:
    make_project(tmp_path, make_pdf, {"alpha": [PageSpec(paragraphs=["Alpha text."])]})
    outcome = invoke(tmp_path, "build", "--skip-index", "--only", "nope")
    assert outcome.exit_code == 2
    assert "nope" in outcome.output


def test_a_broken_manifest_is_a_clear_error(tmp_path: Path) -> None:
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "corpus.toml").write_text("# empty\n", encoding="utf-8")
    outcome = invoke(tmp_path, "build", "--skip-index")
    assert outcome.exit_code == 1
    assert "documents" in outcome.output
