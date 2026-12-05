"""Page pictures and passage rectangles for the document preview.

The browser shows a picture of the page and draws rectangles over it, so the rectangles are
fractions of the page (0 to 1, from the top left of the picture) and work at any size.

To find a passage on its page, the passage's words are aligned in order with the page's words
(`difflib.SequenceMatcher`). Runs of fewer than two matching words are chance and are ignored.
Matched words are merged into one rectangle per line, and per table cell: words on one line that
are further apart than ordinary word spacing start a new rectangle.

The passage was cut from the same PDF text, so its words normally match one to one. What this
cannot do: mark text that is not in the PDF's text layer (a scanned page has no words to find, so
no rectangle is returned), or tell two identical passages on one page apart (the first is marked).
"""

import re
import unicodedata
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from difflib import SequenceMatcher
from pathlib import Path

import pymupdf

# x0, y0, x1, y1 as fractions of the displayed page.
Box = tuple[float, float, float, float]

MIN_RUN = 2  # a match of one word is chance
# On one line, a gap wider than this many text heights is not a word space but a column or a table
# cell border (a word space is about a third of a text height).
GAP_FACTOR = 2.0
_EDGE_SYMBOLS = re.compile(r"^[\W_]+|[\W_]+$")
_INVISIBLE = {"Cc", "Cf"}  # control and format characters, such as a soft hyphen


class PageOutOfRange(ValueError):
    """The document has no such page."""


def page_count(pdf_path: Path) -> int:
    """The number of pages. Raises `RuntimeError` if the file is missing or is not a PDF."""
    with pymupdf.open(pdf_path) as document:
        return int(document.page_count)


@contextmanager
def _open_page(pdf_path: Path, number: int) -> Iterator[pymupdf.Page]:
    """Page `number` (1-based). The message never names the file."""
    with pymupdf.open(pdf_path) as document:
        if not 1 <= number <= document.page_count:
            raise PageOutOfRange(
                f"page {number} does not exist: the document has {document.page_count} pages"
            )
        yield document[number - 1]


def render_page_png(pdf_path: Path, page: int, scale: float = 1.6) -> bytes:
    """A picture of page `page` (1-based). `scale` is pixels per PDF point: 1.6 gives about
    130 dots per inch, sharp enough to read a table and small enough to load quickly."""
    if scale <= 0:
        raise ValueError("scale must be more than 0")
    with _open_page(pdf_path, page) as view:
        pixmap = view.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        return bytes(pixmap.tobytes("png"))


def _normal(word: str) -> str:
    """A word reduced to what can be compared: ligatures expanded, case and invisible characters
    and surrounding punctuation gone. A word that is only symbols (a table's `|`) becomes empty."""
    text = unicodedata.normalize("NFKC", word)
    text = "".join(char for char in text if unicodedata.category(char) not in _INVISIBLE)
    return _EDGE_SYMBOLS.sub("", text.casefold())


def align_words(page_words: Sequence[str], passage_words: Sequence[str]) -> list[int]:
    """The positions in `page_words` that belong to the passage, in order.

    Words that are only symbols are left out of the comparison on both sides and never returned.
    """
    page = [(position, text) for position, word in enumerate(page_words) if (text := _normal(word))]
    passage = [text for word in passage_words if (text := _normal(word))]
    matcher = SequenceMatcher(None, [text for _, text in page], passage, autojunk=False)
    found: list[int] = []
    for block in matcher.get_matching_blocks():
        if block.size >= MIN_RUN:
            found.extend(page[index][0] for index in range(block.a, block.a + block.size))
    return found


def locate_passage(pdf_path: Path, page: int, text: str) -> list[Box]:
    """The rectangles of `text` on page `page` (1-based), in reading order; none if the passage's
    words are not on the page. Raises `PageOutOfRange` for a page the document does not have and
    `RuntimeError` for a file that cannot be read."""
    with _open_page(pdf_path, page) as view:
        words = view.get_text("words")  # (x0, y0, x1, y1, text, block, line, word number)
        matched = align_words([word[4] for word in words], text.split())
        to_view, width, height = view.rotation_matrix, view.rect.width, view.rect.height
        boxes: list[Box] = []
        for group in _lines(words, matched):
            rect = (
                pymupdf.Rect(
                    min(word[0] for word in group),
                    min(word[1] for word in group),
                    max(word[2] for word in group),
                    max(word[3] for word in group),
                )
                * to_view
            )  # word coordinates are those of the unrotated page
            boxes.append(
                (
                    _fraction(rect.x0 / width),
                    _fraction(rect.y0 / height),
                    _fraction(rect.x1 / width),
                    _fraction(rect.y1 / height),
                )
            )
        return boxes


def _fraction(value: float) -> float:
    return round(min(max(value, 0.0), 1.0), 4)


def _lines(
    words: Sequence[tuple[float, ...]], matched: Sequence[int]
) -> list[list[tuple[float, ...]]]:
    """Group matched words into runs on one line with ordinary spacing between them."""
    groups: list[list[tuple[float, ...]]] = []
    previous: int | None = None
    for position in matched:
        word = words[position]
        if previous is not None and _continues(words, previous, position):
            groups[-1].append(word)
        else:
            groups.append([word])
        previous = position
    return groups


def _continues(words: Sequence[tuple[float, ...]], before: int, after: int) -> bool:
    """Is word `after` next to word `before` on the same line, with nothing in between?"""
    if any(_normal(str(words[between][4])) for between in range(before + 1, after)):
        return False  # a word that is not part of the passage lies between them
    first, second = words[before], words[after]
    if first[5:7] != second[5:7]:  # not the same block and line
        return False
    gap = second[0] - first[2]
    return gap <= GAP_FACTOR * max(first[3] - first[1], second[3] - second[1])
