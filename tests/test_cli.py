"""The command line: `orbitdocs build`."""

import json
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from conftest import PARAGRAPH, MakePdf, PageSpec, make_project
from orbitdocs.cli import app
from orbitdocs.store import VectorStore

runner = CliRunner()


def invoke(root: Path, *args: str, embedder: str = "hashing-256"):  # noqa: ANN201
    env = {"ORBITDOCS_ROOT": str(root), "ORBITDOCS_EMBEDDER": embedder}
    return runner.invoke(app, list(args), env=env)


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
    assert not index_folder(tmp_path).exists()  # --skip-index builds no index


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


def index_folder(root: Path) -> Path:
    return root / "data" / "index"


def test_build_indexes_every_chunk_and_says_so(tmp_path: Path, make_pdf: MakePdf) -> None:
    pages = [PageSpec(paragraphs=[PARAGRAPH]), PageSpec(paragraphs=[PARAGRAPH + " Second page."])]
    make_project(tmp_path, make_pdf, {"alpha": pages})
    outcome = invoke(tmp_path, "build")
    assert outcome.exit_code == 0, outcome.output
    assert "Indexed 2 chunks" in outcome.output
    store = VectorStore(index_folder(tmp_path))
    assert store.count() == 2
    meta = store.read_meta()
    assert meta is not None
    assert (meta.embedder, meta.count) == ("hashing-256", 2)
    store.close()


def test_building_twice_leaves_the_same_index(tmp_path: Path, make_pdf: MakePdf) -> None:
    make_project(tmp_path, make_pdf, {"alpha": [PageSpec(paragraphs=[PARAGRAPH])]})
    assert invoke(tmp_path, "build").exit_code == 0
    assert invoke(tmp_path, "build").exit_code == 0
    store = VectorStore(index_folder(tmp_path))
    assert store.count() == 1
    store.close()


def test_a_rebuild_drops_documents_that_left_the_corpus(tmp_path: Path, make_pdf: MakePdf) -> None:
    both = {"a": [PageSpec(paragraphs=["Alpha text, long enough to count."])]}
    both["b"] = [PageSpec(paragraphs=["Beta text, long enough to count."])]
    make_project(tmp_path, make_pdf, both)
    assert invoke(tmp_path, "build").exit_code == 0
    make_project(tmp_path, make_pdf, {"a": both["a"]})
    assert invoke(tmp_path, "build").exit_code == 0
    store = VectorStore(index_folder(tmp_path))
    assert store.count() == 1
    store.close()


def test_no_index_is_built_when_a_document_could_not_be_read(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    make_project(
        tmp_path, make_pdf, {"good": [PageSpec(paragraphs=[PARAGRAPH])], "bad": "not a PDF"}
    )
    outcome = invoke(tmp_path, "build")
    assert outcome.exit_code == 1
    assert "index was not built" in outcome.output.lower()
    assert not index_folder(tmp_path).exists()


def test_an_unknown_embedder_is_a_usage_error(tmp_path: Path, make_pdf: MakePdf) -> None:
    make_project(tmp_path, make_pdf, {"alpha": [PageSpec(paragraphs=[PARAGRAPH])]})
    outcome = invoke(tmp_path, "build", embedder="nope")
    assert outcome.exit_code == 2
    assert "nope" in outcome.output


def test_an_index_in_use_elsewhere_is_reported_not_crashed_on(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    make_project(tmp_path, make_pdf, {"alpha": [PageSpec(paragraphs=[PARAGRAPH])]})
    holder = VectorStore(index_folder(tmp_path))
    outcome = invoke(tmp_path, "build")
    holder.close()
    assert outcome.exit_code == 1
    assert "another orbitdocs process" in outcome.output


def test_a_corpus_without_any_text_is_not_indexed(tmp_path: Path, make_pdf: MakePdf) -> None:
    make_project(tmp_path, make_pdf, {"scan": [PageSpec(image_only=True)]})
    outcome = invoke(tmp_path, "build")
    assert outcome.exit_code == 1
    assert "no text" in outcome.output.lower()


def test_a_missing_embedding_library_says_how_to_install_it(
    tmp_path: Path, make_pdf: MakePdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_project(tmp_path, make_pdf, {"alpha": [PageSpec(paragraphs=[PARAGRAPH])]})
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    outcome = invoke(tmp_path, "build", embedder="bge-m3")
    assert outcome.exit_code == 1
    assert "pip install sentence-transformers" in outcome.output
