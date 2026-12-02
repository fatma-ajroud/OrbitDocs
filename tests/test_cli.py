"""The command line: `orbitdocs build`."""

import json
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from conftest import PARAGRAPH, MakePdf, PageSpec, make_project
from orbitdocs.cli import app, format_search
from orbitdocs.retrieve import RetrievalResult
from orbitdocs.store import VectorStore
from orbitdocs.types import Chunk, Hit

runner = CliRunner()


def invoke(  # noqa: ANN201
    root: Path, *args: str, embedder: str = "hashing-256", reranker: str = "lexical"
):
    env = {
        "ORBITDOCS_ROOT": str(root),
        "ORBITDOCS_EMBEDDER": embedder,
        "ORBITDOCS_RERANKER": reranker,
    }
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


MASS = (
    "The maximum mass of a 1U CubeSat is 2 kg, and the mass must be measured before it is "
    "handed over for integration."
)
RADIO = "Radio licensing is the responsibility of the developer and must be requested early."


def built_project(tmp_path: Path, make_pdf: MakePdf) -> None:
    make_project(
        tmp_path,
        make_pdf,
        {"alpha": [PageSpec(paragraphs=[MASS])], "beta": [PageSpec(paragraphs=[RADIO])]},
    )
    manifest = tmp_path / "config" / "corpus.toml"
    text = manifest.read_text("utf-8").replace(
        'short_title = "alpha"', 'short_title = "Alpha Guide"'
    )
    manifest.write_text(
        text.replace('short_title = "beta"', 'short_title = "Beta Manual"'), "utf-8"
    )
    assert invoke(tmp_path, "build").exit_code == 0


def result_rows(output: str) -> list[str]:
    """The lines of a `search` table below its header and rule."""
    lines = [line for line in output.splitlines() if line.strip()]
    start = next(i for i, line in enumerate(lines) if line.startswith("rank"))
    return lines[start + 2 :]


def test_search_lists_the_best_passages_with_title_page_and_scores(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    built_project(tmp_path, make_pdf)
    outcome = invoke(tmp_path, "search", "maximum mass of a 1U CubeSat")
    assert outcome.exit_code == 0, outcome.output
    first, second = result_rows(outcome.output)
    assert first.split()[:2] == ["1", "Alpha"]
    assert "The maximum mass of a 1U CubeSat is 2 kg" in first
    assert first.rstrip().endswith("…")  # the preview is cut at 100 characters
    assert "Beta Manual" in second
    header = outcome.output[outcome.output.index("rank") :].splitlines()[0]
    assert header.split()[:6] == ["rank", "document", "page", "dense", "rerank", "passage"]


def test_search_can_be_limited_to_chosen_documents(tmp_path: Path, make_pdf: MakePdf) -> None:
    built_project(tmp_path, make_pdf)
    outcome = invoke(tmp_path, "search", "maximum mass of a 1U CubeSat", "--doc", "beta")
    assert outcome.exit_code == 0, outcome.output
    (row,) = result_rows(outcome.output)
    assert "Beta Manual" in row


def test_search_top_limits_the_number_of_results(tmp_path: Path, make_pdf: MakePdf) -> None:
    built_project(tmp_path, make_pdf)
    outcome = invoke(tmp_path, "search", "maximum mass of a 1U CubeSat", "--top", "1")
    assert len(result_rows(outcome.output)) == 1


def test_search_with_an_unknown_document_is_a_usage_error(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    built_project(tmp_path, make_pdf)
    outcome = invoke(tmp_path, "search", "mass", "--doc", "nope")
    assert outcome.exit_code == 2
    assert "nope" in outcome.output


@pytest.mark.parametrize("args", [["   "], ["mass", "--top", "0"]])
def test_search_refuses_an_empty_question_or_a_zero_top(
    tmp_path: Path, make_pdf: MakePdf, args: list[str]
) -> None:
    built_project(tmp_path, make_pdf)
    assert invoke(tmp_path, "search", *args).exit_code == 2


def test_search_before_a_build_says_to_build(tmp_path: Path, make_pdf: MakePdf) -> None:
    make_project(tmp_path, make_pdf, {"alpha": [PageSpec(paragraphs=[MASS])]})
    outcome = invoke(tmp_path, "search", "mass")
    assert outcome.exit_code == 1
    assert "orbitdocs build" in outcome.output
    assert not index_folder(tmp_path).exists()  # asking must not create an empty index


def test_search_with_another_embedder_than_the_index_was_built_with_is_refused(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    built_project(tmp_path, make_pdf)
    outcome = invoke(tmp_path, "search", "mass", embedder="bge-m3")
    assert outcome.exit_code == 1
    assert "orbitdocs build" in outcome.output


def test_a_missing_reranking_library_says_how_to_install_it(
    tmp_path: Path, make_pdf: MakePdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    built_project(tmp_path, make_pdf)
    monkeypatch.setitem(sys.modules, "transformers", None)
    outcome = invoke(tmp_path, "search", "mass", reranker="bge-reranker-v2-m3")
    assert outcome.exit_code == 1
    assert "pip install transformers torch" in outcome.output


def test_an_unknown_reranker_is_a_usage_error(tmp_path: Path, make_pdf: MakePdf) -> None:
    built_project(tmp_path, make_pdf)
    outcome = invoke(tmp_path, "search", "mass", reranker="nope")
    assert outcome.exit_code == 2
    assert "nope" in outcome.output


def test_search_while_the_index_is_in_use_elsewhere_is_reported(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    built_project(tmp_path, make_pdf)
    holder = VectorStore(index_folder(tmp_path))
    outcome = invoke(tmp_path, "search", "mass")
    holder.close()
    assert outcome.exit_code == 1
    assert "another orbitdocs process" in outcome.output


def a_hit(id: str, doc_id: str, page: int, score: float) -> Hit:
    chunk = Chunk(id, doc_id, page, "", "text", "en", f"Text of {id}.")
    return Hit(chunk, score)


def test_the_search_table_shows_where_each_passage_ranked_in_the_vector_search() -> None:
    x, y, z = a_hit("x", "alpha", 4, 0.9), a_hit("y", "alpha", 5, 0.8), a_hit("z", "beta", 6, 0.7)
    result = RetrievalResult(dense=[x, y, z], reranked=[Hit(z.chunk, 0.95), Hit(x.chunk, 0.40)])
    first, second = format_search(result, {"alpha": "Alpha", "beta": "Beta"}).splitlines()[2:]
    assert first.split()[:5] == ["1", "Beta", "6", "3", "0.95"]
    assert second.split()[:5] == ["2", "Alpha", "4", "1", "0.40"]


def test_the_search_table_says_so_when_nothing_was_found() -> None:
    assert format_search(RetrievalResult([], []), {}) == "No passages found."


def test_piped_output_is_utf8_whatever_the_console_code_page() -> None:
    # On Windows a pipe gets the legacy code page, which turns an apostrophe into a block and
    # crashes on characters it lacks. PYTHONIOENCODING=cp1252 gives Linux the same behaviour.
    import os
    import subprocess

    code = (
        "from orbitdocs.cli import use_utf8_output; use_utf8_output(); "
        "print('d\\u00e9j\\u00e0 \\u0394')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    assert result.stdout.decode("utf-8").strip() == "déjà Δ"


def test_a_terminal_keeps_its_own_encoding() -> None:
    from orbitdocs.cli import use_utf8_output

    class Terminal:
        encoding = "cp437"
        reconfigured = False

        def isatty(self) -> bool:
            return True

        def reconfigure(self, **_: str) -> None:
            self.reconfigured = True

    terminal = Terminal()
    use_utf8_output(terminal)
    assert terminal.reconfigured is False


def test_the_command_itself_switches_to_utf8_when_piped(tmp_path: Path, make_pdf: MakePdf) -> None:
    import os
    import subprocess

    built_project(tmp_path, make_pdf)
    env = {
        **os.environ,
        "PYTHONIOENCODING": "cp1252",
        "ORBITDOCS_ROOT": str(tmp_path),
        "ORBITDOCS_EMBEDDER": "hashing-256",
        "ORBITDOCS_RERANKER": "lexical",
    }
    result = subprocess.run(
        [sys.executable, "-c", "from orbitdocs.cli import app; app()", "search", "mass"]
        + ["--doc", "déjà"],
        capture_output=True,
        env=env,
        check=False,
    )
    assert result.returncode == 2
    assert "déjà" in result.stderr.decode("utf-8")
