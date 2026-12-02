"""Shared test helpers. `make_pdf` draws small, fully known PDFs so extraction can be tested
against exact expectations instead of against a real document that may change."""

import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import pymupdf
import pytest
from typer.testing import CliRunner

from fakes import FakeModelServer
from orbitdocs.cli import app
from orbitdocs.settings import Settings

PAGE_WIDTH, PAGE_HEIGHT = 595, 842  # A4 in points


@dataclass
class PageSpec:
    """What to draw on one page. Everything is optional."""

    header: str | None = None  # small text at the top, like a running header
    footer: str | None = None  # small text at the bottom, like "Page 3"
    heading: str | None = None  # 16 pt bold
    paragraphs: Sequence[str] = ()  # 11 pt, each in its own text box
    table: Sequence[Sequence[str]] | None = None  # drawn with ruled cell borders
    dot_leader: str | None = None  # a contents-page line such as "Intro ........ 5"
    image_only: bool = False  # draws a picture and no body text
    # A heading and the paragraph under it drawn as ONE text block (the PDF does not separate
    # them), as some real documents do: (heading, paragraph).
    merged_heading_and_body: tuple[str, str] | None = None


def _draw_page(page: pymupdf.Page, spec: PageSpec) -> None:
    if spec.header:
        page.insert_text((72, 40), spec.header, fontsize=9, fontname="helv")
    if spec.footer:
        page.insert_text((72, 810), spec.footer, fontsize=9, fontname="helv")
    if spec.image_only:
        picture = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 120, 120), False)
        picture.clear_with(180)
        page.insert_image(pymupdf.Rect(100, 200, 300, 400), pixmap=picture)
        return
    if spec.heading:
        page.insert_text((72, 110), spec.heading, fontsize=16, fontname="hebo")
    if spec.merged_heading_and_body:
        heading, body = spec.merged_heading_and_body
        page.insert_htmlbox(
            pymupdf.Rect(72, 90, PAGE_WIDTH - 72, 190),
            f"<h2 style='font-size:16pt;margin:0'>{heading}</h2>"
            f"<p style='font-size:11pt;margin:0'>{body}</p>",
        )
    y = 200
    for paragraph in spec.paragraphs:
        page.insert_textbox(
            pymupdf.Rect(72, y, PAGE_WIDTH - 72, y + 60), paragraph, fontsize=11, fontname="helv"
        )
        y += 80
    if spec.dot_leader:
        page.insert_text((72, 520), spec.dot_leader, fontsize=11, fontname="helv")
    if spec.table:
        top, cell_w, cell_h = 560, 100, 22
        for row_index, row in enumerate(spec.table):
            for col_index, cell in enumerate(row):
                x0 = 72 + col_index * cell_w
                y0 = top + row_index * cell_h
                page.draw_rect(pymupdf.Rect(x0, y0, x0 + cell_w, y0 + cell_h), width=0.8)
                page.insert_text((x0 + 6, y0 + 15), cell, fontsize=10, fontname="helv")


MakePdf = Callable[[Path, Sequence[PageSpec]], Path]


@pytest.fixture
def make_pdf() -> MakePdf:
    def build(path: Path, pages: Sequence[PageSpec]) -> Path:
        document = pymupdf.open()
        for spec in pages:
            _draw_page(document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT), spec)
        document.save(path)
        document.close()
        return path

    return build


PARAGRAPH = "The structure must withstand the loads of launch and survive deployment into orbit."


def make_project(
    root: Path, make_pdf: MakePdf, documents: dict[str, list[PageSpec] | str | None]
) -> Settings:
    """A project folder with a manifest and one PDF per document. A page list is drawn as a
    PDF, a string becomes a file that is not a PDF, None leaves the file out."""
    (root / "config").mkdir(exist_ok=True)
    raw = root / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = ""
    for doc_id, content in documents.items():
        if isinstance(content, str):
            (raw / f"{doc_id}.pdf").write_text(content, encoding="utf-8")
        elif content is not None:
            make_pdf(raw / f"{doc_id}.pdf", content)
        manifest += (
            f'[[documents]]\nid = "{doc_id}"\ntitle = "Doc {doc_id}"\n'
            f'short_title = "{doc_id}"\nfile = "{doc_id}.pdf"\n\n'
        )
    (root / "config" / "corpus.toml").write_text(manifest, encoding="utf-8")
    return Settings.from_env({"ORBITDOCS_ROOT": str(root)})


@pytest.fixture
def server() -> Iterator[FakeModelServer]:
    srv = FakeModelServer()
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()


runner = CliRunner()


def invoke(  # noqa: ANN201
    root: Path,
    *args: str,
    embedder: str = "hashing-256",
    reranker: str = "lexical",
    env: dict[str, str] | None = None,
):
    variables = {
        "ORBITDOCS_ROOT": str(root),
        "ORBITDOCS_EMBEDDER": embedder,
        "ORBITDOCS_RERANKER": reranker,
        **(env or {}),
    }
    return runner.invoke(app, list(args), env=variables)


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
