"""Turn one PDF into blocks of text and tables, each tagged with its page number.

Only what the later stages need is recorded: the text, the page, and for text the font size and
boldness (the chunker uses them to recognise headings). Layout is not rebuilt beyond that.

What is removed, because it is noise in a search index:
  * pages the manifest lists in `skip_pages` (covers, contents, drawings);
  * running headers and footers: a line in the top or bottom 8 % of a page whose text, with
    digits replaced by `#`, repeats on more than half of the pages ("Page 3" and "Page 4" both
    become "Page #"). Only for documents of 4 pages or more, since a repeat is meaningless in
    a shorter one;
  * contents lines with dot leaders ("Introduction ........ 5").
A page that has almost no text after that is reported in `flagged_pages`: it is probably a scan
or a drawing, and this project does no OCR.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from unicodedata import category

import pymupdf

from orbitdocs.types import DocumentSpec

_MARGIN_BAND = 0.08  # fraction of the page height, at the top and at the bottom
_MIN_PAGES_FOR_MARGINS = 4
_MIN_TEXT_CHARS = 20
_LEADER = re.compile(r"(?:\.\s?){4,}|…{2,}")
_DIGITS = re.compile(r"\d+")

Box = tuple[float, float, float, float]

pymupdf.no_recommend_layout()  # silence its advertisement for an optional add-on we do not use


class ExtractionError(Exception):
    """The PDF could not be read."""


@dataclass(frozen=True)
class Block:
    """A run of text in one style, or one table. Tables carry `size` 0 and `bold` False."""

    page: int
    kind: Literal["text", "table"]
    text: str
    size: float
    bold: bool


@dataclass
class ExtractResult:
    blocks: list[Block]
    pages_read: int
    pages_skipped: int
    flagged_pages: list[int]


@dataclass(frozen=True)
class _Line:
    text: str
    box: Box
    size: float
    bold: bool

    @property
    def center_y(self) -> float:
        return (self.box[1] + self.box[3]) / 2

    @property
    def center_x(self) -> float:
        return (self.box[0] + self.box[2]) / 2


@dataclass(frozen=True)
class _Table:
    box: Box
    text: str


@dataclass(frozen=True)
class _RawPage:
    height: float
    text_blocks: list[list[_Line]]  # the PDF's own grouping of lines, in its own order
    tables: list[_Table]


def extract_document(pdf_path: Path, spec: DocumentSpec) -> ExtractResult:
    """Read every page of `pdf_path` that the manifest does not skip."""
    try:
        with pymupdf.open(pdf_path) as document:
            return _extract(document, spec)
    except (RuntimeError, ValueError, OSError) as error:
        raise ExtractionError(f"cannot read {pdf_path.name}: {error}") from error


def _extract(document: pymupdf.Document, spec: DocumentSpec) -> ExtractResult:
    skipped = {page for page in spec.skip_pages if page <= document.page_count}
    numbers = [n for n in range(1, document.page_count + 1) if n not in skipped]
    raw = {n: _read_page(document[n - 1]) for n in numbers}

    repeated: set[str] = set()
    if document.page_count >= _MIN_PAGES_FOR_MARGINS:
        repeated = _repeated_margin_texts(raw)

    blocks: list[Block] = []
    flagged: list[int] = []
    for number in numbers:
        page_blocks, chars = _page_blocks(number, raw[number], repeated)
        blocks.extend(page_blocks)
        if chars < _MIN_TEXT_CHARS:
            flagged.append(number)
    return ExtractResult(
        blocks=blocks,
        pages_read=len(numbers),
        pages_skipped=len(skipped),
        flagged_pages=flagged,
    )


def _read_page(page: pymupdf.Page) -> _RawPage:
    text_blocks: list[list[_Line]] = []
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:  # 0 is text, 1 is an image
            continue
        lines = [line for raw in block["lines"] if (line := _make_line(raw)) is not None]
        if lines:
            text_blocks.append(lines)
    tables = [t for found in page.find_tables().tables if (t := _make_table(found)) is not None]
    return _RawPage(height=page.rect.height, text_blocks=text_blocks, tables=tables)


def _make_line(raw: dict[str, Any]) -> _Line | None:
    spans = raw["spans"]
    raw_text = "".join(span["text"] for span in spans)
    # Some PDFs carry control characters (a BEL where a tab or a soft hyphen was); drop them.
    text = " ".join("".join(c for c in raw_text if c.isspace() or category(c) != "Cc").split())
    if not text:
        return None
    main = max(spans, key=lambda span: len(span["text"]))  # the style most of the line uses
    bold = bool(main["flags"] & 16) or "bold" in main["font"].lower()
    return _Line(text=text, box=tuple(raw["bbox"]), size=float(main["size"]), bold=bold)


def _make_table(found: Any) -> _Table | None:
    # Merged cells come out empty ("1U |  |  | 2.00"); dropping them keeps each row readable.
    rows = [
        [text for cell in row if (text := " ".join((cell or "").split()))]
        for row in found.extract()
    ]
    rows = [row for row in rows if row]
    # A bordered call-out box or a figure is not a table: in a table most rows have at least two
    # filled cells. A box that is rejected here stays ordinary text.
    wide = sum(1 for row in rows if len(row) >= 2)
    if wide < 2 or wide * 2 < len(rows):
        return None
    return _Table(box=tuple(found.bbox), text="\n".join(" | ".join(row) for row in rows))


def _in_margin(line: _Line, height: float) -> bool:
    return line.center_y < _MARGIN_BAND * height or line.center_y > (1 - _MARGIN_BAND) * height


def _margin_key(text: str) -> str:
    return _DIGITS.sub("#", text)


def _repeated_margin_texts(raw: dict[int, _RawPage]) -> set[str]:
    """Margin lines (digits masked) that appear on more than half of the pages."""
    pages_with: dict[str, int] = {}
    for page in raw.values():
        keys = {
            _margin_key(line.text)
            for lines in page.text_blocks
            for line in lines
            if _in_margin(line, page.height)
        }
        for key in keys:
            pages_with[key] = pages_with.get(key, 0) + 1
    return {key for key, count in pages_with.items() if count > len(raw) / 2}


def _inside(line: _Line, table: _Table) -> bool:
    x0, y0, x1, y1 = table.box
    return x0 <= line.center_x <= x1 and y0 <= line.center_y <= y1


def _page_blocks(number: int, page: _RawPage, repeated: set[str]) -> tuple[list[Block], int]:
    """The blocks of one page in reading order, and how many characters of text it holds."""
    out: list[Block] = []
    pending = sorted(page.tables, key=lambda table: table.box[1])  # top to bottom
    chars = sum(len(table.text) for table in pending)

    def emit_tables_above(y: float) -> None:
        while pending and pending[0].box[1] <= y:
            out.append(Block(number, "table", pending.pop(0).text, 0.0, False))

    for lines in page.text_blocks:
        kept = [
            line
            for line in lines
            if not any(_inside(line, table) for table in page.tables)
            and not (_in_margin(line, page.height) and _margin_key(line.text) in repeated)
        ]
        if not kept:
            continue
        emit_tables_above(min(line.box[1] for line in kept))
        chars += sum(len(line.text) for line in kept)
        out.extend(_runs(number, [line for line in kept if not _LEADER.search(line.text)]))
    emit_tables_above(float("inf"))
    return out, chars


def _runs(number: int, lines: list[_Line]) -> list[Block]:
    """Join consecutive lines of one style into a block. A PDF can put a heading and its
    paragraph in one text block, and the heading must stay recognisable on its own."""
    blocks: list[Block] = []
    run: list[_Line] = []
    for line in lines:
        if run and (_size_key(line.size), line.bold) != (_size_key(run[0].size), run[0].bold):
            blocks.append(_to_block(number, run))
            run = []
        run.append(line)
    if run:
        blocks.append(_to_block(number, run))
    return blocks


def _size_key(size: float) -> float:
    return round(size * 2) / 2  # sizes within a quarter point count as the same size


def _to_block(number: int, run: list[_Line]) -> Block:
    return Block(
        page=number,
        kind="text",
        text=" ".join(line.text for line in run),
        size=_size_key(run[0].size),
        bold=run[0].bold,
    )
