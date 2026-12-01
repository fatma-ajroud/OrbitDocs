"""Split the extracted blocks of one document into passages ("chunks") for the index.

The rules, in the order they matter:
  * A chunk never crosses a page, so its page number is exact and a citation can open that page.
  * Headings (see `_is_heading`) start sections. A chunk keeps the path of headings above it,
    for example "2 Specification > 2.3 Electrical", in `heading`; the heading text is not repeated
    inside `text`.
  * Paragraphs are packed into chunks of at most `max_chars` characters. A longer paragraph is cut
    at sentence boundaries and the last sentence(s) of a piece, up to `overlap` characters, start
    the next piece, so a sentence is not stranded at a cut.
  * A section shorter than `min_chars` is merged into the next section on the same page.
  * A table becomes one chunk, or several groups of rows that each repeat the header row.

Nothing here depends on the language of the text.
"""

import hashlib
import re
from dataclasses import dataclass, field
from typing import Literal

from orbitdocs.ingest.extract import Block, ExtractResult
from orbitdocs.types import Chunk, DocumentSpec

# A block is a heading when it is short and either clearly larger than the body text or bold.
# Both numbers are judgement calls, not measured values.
HEADING_SIZE_RATIO = 1.2
HEADING_MAX_CHARS = 120
TITLE_MAX_WORDS_WITH_PERIOD = 4  # a bold line that ends in a period is a sentence if longer
MIN_LETTERS = 3  # a text passage with fewer letters than this is page furniture, not content
BOLD_HEADING_MAX_CHARS = 80  # bold text at body size is only a heading when it is this short

# A sentence ends at . ! ? or an ellipsis followed by a space, optionally after a closing quote
# or bracket. Inverted marks (¿ ¡) need no rule: they open the sentence that follows the space.
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|(?<=[.!?…][”’\"')\]])\s+")
_NUMBER_ONLY = re.compile(r"\d+(?:\.\d+)*\.?")
_NUMBERING = re.compile(r"(\d+(?:\.\d+)*)\.?(?:\s|$)")
# A list marker on its own line ("1.", "•") belongs with the item after it.
_LIST_MARKER = re.compile(r"(?:\d+[.)]|[•·▪◦–-])")
_REPEAT_HEADER_MAX_SHARE = 3  # a header row longer than max_chars / 3 is not repeated


def chunk_id(doc_id: str, page: int, index: int) -> str:
    """A stable id: the same document, page and position always give the same id."""
    return hashlib.sha1(f"{doc_id}|{page}|{index}".encode()).hexdigest()[:16]


@dataclass(frozen=True)
class _Head:
    page: int
    text: str
    size: float
    depth: int | None  # 2 for "2.3 Electrical", None when the heading has no number


@dataclass(frozen=True)
class _Para:
    page: int
    text: str


@dataclass(frozen=True)
class _Tab:
    page: int
    text: str


@dataclass
class _Section:
    """The text of one section on one page. `title` is set when the section starts here."""

    page: int
    path: str
    title: str | None
    paragraphs: list[str] = field(default_factory=list)

    def own_lines(self) -> list[str]:
        return ([self.title] if self.title else []) + self.paragraphs

    def length(self) -> int:
        return len("\n".join(self.paragraphs))


@dataclass(frozen=True)
class _TableUnit:
    page: int
    path: str
    text: str


def chunk_document(
    result: ExtractResult,
    spec: DocumentSpec,
    *,
    max_chars: int = 1500,
    min_chars: int = 300,
    overlap: int = 150,
) -> list[Chunk]:
    """Turn the blocks of one document into chunks, in reading order."""
    units = _merge_small(_sections(_classify(result.blocks)), min_chars)
    per_page: dict[int, int] = {}
    chunks: list[Chunk] = []
    for unit in units:
        if isinstance(unit, _TableUnit):
            kind: Literal["text", "table"] = "table"
            texts = _table_chunks(unit.text, max_chars, overlap)
        else:
            kind = "text"
            texts = _pack(unit.paragraphs, max_chars, overlap)
        for text in texts:
            if kind == "text" and sum(char.isalpha() for char in text) < MIN_LETTERS:
                continue  # numbers and symbols, such as what is left of a table of contents
            index = per_page.get(unit.page, 0)
            per_page[unit.page] = index + 1
            chunks.append(
                Chunk(
                    id=chunk_id(spec.id, unit.page, index),
                    doc_id=spec.id,
                    page=unit.page,
                    heading=unit.path,
                    kind=kind,
                    language=spec.language,
                    text=text,
                )
            )
    return chunks


# --- Step 1: tell headings, paragraphs and tables apart -------------------------------------


def _body_size(blocks: list[Block]) -> float:
    """The font size of most of the text: the median size, weighted by text length."""
    weighted = sorted((b.size, len(b.text)) for b in blocks if b.kind == "text" and b.size > 0)
    total = sum(weight for _, weight in weighted)
    seen = 0
    for size, weight in weighted:
        seen += weight
        if seen * 2 >= total:
            return size
    return 0.0


def _is_heading(block: Block, body_size: float) -> bool:
    if block.kind != "text":
        return False
    if not _has_words(block.text) or block.text.endswith("!"):
        return False  # a bullet, a drop cap, or a callout label such as "WARNING!"
    larger = body_size > 0 and block.size >= HEADING_SIZE_RATIO * body_size
    if larger:
        return len(block.text) <= HEADING_MAX_CHARS
    return (
        block.bold and len(block.text) <= BOLD_HEADING_MAX_CHARS and _reads_as_a_title(block.text)
    )


def _has_words(text: str) -> bool:
    """A section number alone ("2.1") counts; otherwise there must be two letters or more."""
    return bool(_NUMBER_ONLY.fullmatch(text)) or sum(char.isalpha() for char in text) >= 2


def _reads_as_a_title(text: str) -> bool:
    """Tell a bold title from other bold text at body size.

    Bold at body size is also how these PDFs set a term before its definition ("mission
    integrator: You may be..."), a callout label ("WARNING!", "Pictured above:"), the lead sentence
    of a paragraph or a sentence, a link, a fragment that starts in lower case, or a line that stops
    mid-parenthesis. None of that is a title. The checks look only at punctuation and letter case,
    never at words, so they hold in any language.
    """
    numbering = _NUMBERING.match(text)
    rest = text[numbering.end() :] if numbering else text
    first_letter = next((char for char in rest if char.isalpha()), "")
    return not (
        first_letter.islower()  # a line that continues a sentence started elsewhere
        or text.endswith((":", ",", ";", "!"))
        or ": " in rest
        or ". " in rest
        or (text.endswith(".") and len(rest.split()) > TITLE_MAX_WORDS_WITH_PERIOD)
        or "://" in text
        or text.count("(") != text.count(")")
    )


def _depth(text: str) -> int | None:
    match = _NUMBERING.match(text)
    return len(match[1].split(".")) if match else None


def _classify(blocks: list[Block]) -> list[_Head | _Para | _Tab]:
    body_size = _body_size(blocks)
    items: list[_Head | _Para | _Tab] = []
    index = 0
    while index < len(blocks):
        block = blocks[index]
        index += 1
        if block.kind == "table":
            items.append(_Tab(block.page, block.text))
        elif not _is_heading(block, body_size):
            items.append(_Para(block.page, block.text))
        elif _NUMBER_ONLY.fullmatch(block.text):
            # A lone number ("1.") is a heading only when the title follows as the next heading.
            following = blocks[index] if index < len(blocks) else None
            if (
                following is not None
                and following.page == block.page
                and _is_heading(following, body_size)
                and not _NUMBER_ONLY.fullmatch(following.text)
            ):
                index += 1
                title = f"{block.text} {following.text}"
                items.append(_Head(block.page, title, following.size, _depth(block.text)))
            else:
                items.append(_Para(block.page, block.text))
        else:
            items.append(_Head(block.page, block.text, block.size, _depth(block.text)))
    return items


# --- Step 2: group the items into sections, keeping the heading path -------------------------


def _sections(items: list[_Head | _Para | _Tab]) -> list[_Section | _TableUnit]:
    # Headings without a number rank by size: the largest is the top level.
    sizes = sorted(
        {i.size for i in items if isinstance(i, _Head) and i.depth is None}, reverse=True
    )
    stack: list[tuple[int, str]] = []  # (level, text) of the headings above the current text
    units: list[_Section | _TableUnit] = []
    current: _Section | None = None

    def path() -> str:
        return " > ".join(text for _, text in stack)

    for item in items:
        if isinstance(item, _Head):
            level = item.depth if item.depth is not None else 1 + sizes.index(item.size)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, item.text))
            current = _Section(item.page, path(), item.text)
            units.append(current)
        elif isinstance(item, _Tab):
            units.append(_TableUnit(item.page, path(), item.text))
            current = None
        else:
            if current is None or current.page != item.page:
                current = _Section(item.page, path(), None)
                units.append(current)
            _add_paragraph(current.paragraphs, item.text)
    return units


def _add_paragraph(paragraphs: list[str], text: str) -> None:
    if paragraphs and _LIST_MARKER.fullmatch(paragraphs[-1]):
        paragraphs[-1] = f"{paragraphs[-1]} {text}"
    else:
        paragraphs.append(text)


def _merge_small(units: list[_Section | _TableUnit], min_chars: int) -> list[_Section | _TableUnit]:
    """Merge a section shorter than `min_chars` into the next section on the same page. A
    section with a heading and no text produces no chunk of its own: the heading is already in
    the path of what follows."""
    merged: list[_Section | _TableUnit] = []
    waiting: _Section | None = None
    for unit in units:
        if isinstance(unit, _TableUnit):
            if waiting is not None:
                merged.append(waiting)
                waiting = None
            merged.append(unit)
            continue
        if not unit.paragraphs:
            continue
        if waiting is not None:
            if waiting.page == unit.page:
                unit = _Section(
                    unit.page, unit.path, unit.title, waiting.own_lines() + unit.paragraphs
                )
            else:
                merged.append(waiting)
            waiting = None
        if unit.length() < min_chars:
            waiting = unit
        else:
            merged.append(unit)
    if waiting is not None:
        merged.append(waiting)
    return merged


# --- Step 3: cut text into pieces of at most max_chars --------------------------------------


def _pack(paragraphs: list[str], max_chars: int, overlap: int) -> list[str]:
    pieces: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
        else:
            pieces.extend(_split_long(paragraph, max_chars, overlap))
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 1 + len(piece) > max_chars:
            chunks.append(current)
            current = piece
        else:
            current = f"{current}\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks


def _split_long(text: str, max_chars: int, overlap: int) -> list[str]:
    pieces: list[str] = []
    current: list[str] = []
    for sentence in _sentences(text, max_chars):
        if current and len(" ".join([*current, sentence])) > max_chars:
            pieces.append(" ".join(current))
            current = _overlap_tail(current, overlap, max_chars - len(sentence) - 1)
        current.append(sentence)
    if current:
        pieces.append(" ".join(current))
    return pieces


def _sentences(text: str, max_chars: int) -> list[str]:
    out: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        out.extend(_cut_words(sentence, max_chars) if len(sentence) > max_chars else [sentence])
    return out


def _cut_words(text: str, max_chars: int) -> list[str]:
    """Cut text that has no sentence end within the limit: at spaces, or inside a word that is
    itself longer than the limit."""
    parts: list[str] = []
    current = ""
    for word in text.split():
        while len(word) > max_chars:
            if current:
                parts.append(current)
                current = ""
            parts.append(word[:max_chars])
            word = word[max_chars:]
        if current and len(current) + 1 + len(word) > max_chars:
            parts.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    if current:
        parts.append(current)
    return parts


def _overlap_tail(sentences: list[str], overlap: int, room: int) -> list[str]:
    """The last sentences of a piece, up to `overlap` characters, that start the next piece.
    `room` is how many characters the next piece can spend on them."""
    limit = min(overlap, room)
    tail: list[str] = []
    for sentence in reversed(sentences):
        if len(" ".join([sentence, *tail])) > limit:
            break
        tail.insert(0, sentence)
    if not tail and limit > 0:
        # The last sentence is longer than the overlap: repeat its end, from a word boundary.
        fragment = sentences[-1][-limit:]
        if " " in fragment:
            tail = [fragment.split(" ", 1)[1]]
    return tail


def _table_chunks(text: str, max_chars: int, overlap: int) -> list[str]:
    """One chunk for a small table; otherwise groups of rows, each repeating the header row."""
    if len(text) <= max_chars:
        return [text]
    header, *rows = text.split("\n")
    repeat = len(header) * _REPEAT_HEADER_MAX_SHARE <= max_chars
    prefix = f"{header}\n" if repeat else ""
    groups: list[str] = []
    current = ""
    for row in rows:
        if len(prefix) + len(row) > max_chars:
            # A single row longer than a chunk: cut it like a paragraph.
            if current:
                groups.append(current)
                current = ""
            budget = max_chars - len(prefix)
            groups.extend(prefix + part for part in _split_long(row, budget, overlap))
        elif current and len(current) + 1 + len(row) > max_chars:
            groups.append(current)
            current = prefix + row
        else:
            current = f"{current}\n{row}" if current else prefix + row
    if current:
        groups.append(current)
    return groups
