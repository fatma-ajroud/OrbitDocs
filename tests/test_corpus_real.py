"""The real CubeSat PDFs through extraction and chunking.

These read every PDF in data/raw (about two minutes), so they are off by default: run them with
`pytest -m corpus`. They skip themselves when the PDFs are not there.
"""

import re

import pymupdf
import pytest

from orbitdocs.corpus import load_manifest
from orbitdocs.highlight import locate_passage
from orbitdocs.ingest import ingest_corpus
from orbitdocs.ingest.report import IngestReport
from orbitdocs.settings import Settings
from orbitdocs.types import Chunk

pytestmark = pytest.mark.corpus


@pytest.fixture(scope="module")
def settings() -> Settings:
    found = Settings.from_env()
    missing = [
        spec.file
        for spec in load_manifest(found.corpus_path)
        if not (found.raw_dir / spec.file).exists()
    ]
    if missing:
        pytest.skip(f"PDFs not in {found.raw_dir}: {', '.join(missing)}")
    return found


@pytest.fixture(scope="module")
def corpus(settings: Settings) -> tuple[list[Chunk], IngestReport]:
    return ingest_corpus(settings)


def test_every_document_is_read_without_error(corpus: tuple[list[Chunk], IngestReport]) -> None:
    _, report = corpus
    assert [doc.doc_id for doc in report.docs if doc.error] == []
    assert [doc.doc_id for doc in report.docs if doc.chunks == 0] == []


def test_the_cds_mass_table_is_one_clean_table_chunk_on_page_12(
    corpus: tuple[list[Chunk], IngestReport],
) -> None:
    chunks, _ = corpus
    tables = [c for c in chunks if c.doc_id == "cds" and c.page == 12 and c.kind == "table"]
    mass = [c for c in tables if "12U | 24.00" in c.text]
    assert len(mass) == 1
    assert "1U | 2.00" in mass[0].text


def test_the_cds_requirement_about_rail_roughness_is_on_page_12(
    corpus: tuple[list[Chunk], IngestReport],
) -> None:
    chunks, _ = corpus
    assert any(c.doc_id == "cds" and c.page == 12 and "2.2.6" in c.text for c in chunks)


def test_no_chunk_has_dot_leaders_or_control_characters(
    corpus: tuple[list[Chunk], IngestReport],
) -> None:
    chunks, _ = corpus
    control = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
    bad = [c.id for c in chunks if "......" in c.text or control.search(c.text + c.heading)]
    assert bad == []


def test_no_chunk_is_longer_than_the_limit(
    settings: Settings, corpus: tuple[list[Chunk], IngestReport]
) -> None:
    chunks, _ = corpus
    assert [c.id for c in chunks if len(c.text) > settings.chunk_max_chars] == []


def test_every_chunk_points_at_a_page_that_exists(
    settings: Settings, corpus: tuple[list[Chunk], IngestReport]
) -> None:
    chunks, _ = corpus
    page_counts = {
        spec.id: len(pymupdf.open(settings.raw_dir / spec.file))
        for spec in load_manifest(settings.corpus_path)
    }
    bad = [c.id for c in chunks if not 1 <= c.page <= page_counts[c.doc_id]]
    assert bad == []


def test_the_big_report_gets_a_heading_path_on_most_of_its_chunks(
    corpus: tuple[list[Chunk], IngestReport],
) -> None:
    chunks, _ = corpus
    soa = [c for c in chunks if c.doc_id == "soa2026"]
    assert len({c.heading for c in soa}) > 100
    assert sum(1 for c in soa if c.heading) / len(soa) > 0.9


# Two passages in the whole corpus are only a heading ("Appendices", 10 and 16 characters) whose
# words PyMuPDF does not find on the page; anything longer than this must be found.
MIN_HIGHLIGHT_CHARS = 50


def test_every_passage_is_found_on_its_page_so_it_can_be_highlighted(
    settings: Settings, corpus: tuple[list[Chunk], IngestReport]
) -> None:
    chunks, _ = corpus
    pdfs = {spec.id: settings.raw_dir / spec.file for spec in load_manifest(settings.corpus_path)}
    unmarked = [
        f"{c.id} ({len(c.text)} characters)"
        for c in chunks
        if len(c.text) >= MIN_HIGHLIGHT_CHARS and not locate_passage(pdfs[c.doc_id], c.page, c.text)
    ]
    assert unmarked == []
