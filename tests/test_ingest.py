"""Ingesting a corpus: the per-document report, duplicates, and failures that do not stop it."""

import json
from dataclasses import asdict, fields
from pathlib import Path

import pytest

from conftest import PARAGRAPH, MakePdf, PageSpec, make_project
from orbitdocs.ingest import ingest_corpus
from orbitdocs.ingest.report import DocStats, IngestReport, format_report, write_report


def test_duplicates_dropped_and_counted(tmp_path: Path, make_pdf: MakePdf) -> None:
    settings = make_project(
        tmp_path,
        make_pdf,
        {"a": [PageSpec(paragraphs=[PARAGRAPH])], "b": [PageSpec(paragraphs=[PARAGRAPH])]},
    )
    chunks, report = ingest_corpus(settings)
    assert len(chunks) == 1
    assert chunks[0].doc_id == "a"
    by_doc = {d.doc_id: d for d in report.docs}
    assert by_doc["a"].duplicates_dropped == 0
    assert by_doc["b"].duplicates_dropped == 1
    assert by_doc["b"].chunks == 0


def test_duplicate_detection_ignores_whitespace_differences(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    first, second = PARAGRAPH, "Every joint is checked against the drawing before flight."
    settings = make_project(
        tmp_path,
        make_pdf,
        {
            "a": [PageSpec(paragraphs=[first, second])],  # two paragraphs: joined by a line break
            "b": [PageSpec(paragraphs=[first + " " + second])],  # one paragraph: joined by a space
        },
    )
    chunks, _ = ingest_corpus(settings)
    assert len(chunks) == 1


def test_corrupt_document_reported_not_fatal(tmp_path: Path, make_pdf: MakePdf) -> None:
    settings = make_project(
        tmp_path,
        make_pdf,
        {"good": [PageSpec(paragraphs=[PARAGRAPH])], "bad": "this is not a PDF"},
    )
    chunks, report = ingest_corpus(settings)
    assert [c.doc_id for c in chunks] == ["good"]
    by_doc = {d.doc_id: d for d in report.docs}
    assert by_doc["good"].error is None
    assert by_doc["bad"].error is not None
    assert "bad.pdf" in by_doc["bad"].error
    assert by_doc["bad"].chunks == 0


def test_a_missing_pdf_is_reported_not_fatal(tmp_path: Path, make_pdf: MakePdf) -> None:
    settings = make_project(
        tmp_path, make_pdf, {"good": [PageSpec(paragraphs=[PARAGRAPH])], "gone": None}
    )
    chunks, report = ingest_corpus(settings)
    assert len(chunks) == 1
    gone = next(d for d in report.docs if d.doc_id == "gone")
    assert gone.error is not None
    assert "gone.pdf" in gone.error


def test_document_statistics(tmp_path: Path, make_pdf: MakePdf) -> None:
    pages = [
        PageSpec(paragraphs=[PARAGRAPH]),
        PageSpec(
            paragraphs=[PARAGRAPH + " Second page."], table=[["A", "B"], ["1", "2"], ["3", "4"]]
        ),
        PageSpec(image_only=True),
        PageSpec(paragraphs=["A short page, but real text."]),
    ]
    settings = make_project(tmp_path, make_pdf, {"doc": pages})
    chunks, report = ingest_corpus(settings)
    (stats,) = report.docs
    assert stats.pages_read == 4
    assert stats.pages_skipped == 0
    assert stats.chunks == len(chunks)
    assert stats.tables == 1
    assert stats.flagged_pages == [3]
    lengths = sorted(len(c.text) for c in chunks)
    assert (stats.len_min, stats.len_max) == (lengths[0], lengths[-1])
    assert stats.len_min <= stats.len_median <= stats.len_max


def test_only_limits_the_documents_read(tmp_path: Path, make_pdf: MakePdf) -> None:
    settings = make_project(
        tmp_path,
        make_pdf,
        {"a": [PageSpec(paragraphs=["Alpha text."])], "b": [PageSpec(paragraphs=["Beta text."])]},
    )
    chunks, report = ingest_corpus(settings, only=["b"])
    assert [d.doc_id for d in report.docs] == ["b"]
    assert [c.doc_id for c in chunks] == ["b"]


def test_only_with_an_unknown_id_names_it(tmp_path: Path, make_pdf: MakePdf) -> None:
    settings = make_project(tmp_path, make_pdf, {"a": [PageSpec(paragraphs=["Alpha."])]})
    with pytest.raises(ValueError, match="'nope'"):
        ingest_corpus(settings, only=["nope"])


def test_report_written(tmp_path: Path) -> None:
    report = IngestReport(
        docs=[
            DocStats("a", 3, 1, 10, 2, 0, 50, 400, 1400, [2], None),
            DocStats.failed("b", "cannot read b.pdf: broken"),
        ]
    )
    path = tmp_path / "out" / "ingest_report.json"
    write_report(report, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    keys = {f.name for f in fields(DocStats)}
    assert [set(doc) for doc in data["documents"]] == [keys, keys]
    assert data["documents"][0] == asdict(report.docs[0])
    assert data["documents"][1]["error"] == "cannot read b.pdf: broken"


def test_format_report_has_one_row_per_document_and_shows_errors() -> None:
    report = IngestReport(
        docs=[
            DocStats("alpha", 3, 1, 10, 2, 0, 50, 400, 1400, [2], None),
            DocStats.failed("beta", "cannot read beta.pdf: broken"),
        ]
    )
    text = format_report(report)
    assert "alpha" in text and "beta" in text
    assert "cannot read beta.pdf: broken" in text
    assert "10" in text
