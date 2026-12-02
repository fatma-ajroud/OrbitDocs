"""Checks on a written answer. They cannot prove an answer is right; they catch the mistakes a
reader would otherwise have to find by hand: a citation to a passage that was never supplied, a
sentence nobody vouches for, and a number that is not in the passage it cites.

A warning is a string that starts with a code (`unknown_marker:`, `uncited_sentence:`,
`number_not_in_sources:`) so the interface can translate it. Warnings never change the answer.
"""

import re
import unicodedata
from collections.abc import Mapping, Sequence
from decimal import Decimal

from orbitdocs.types import DocumentSpec, Hit

_MARKER = re.compile(r"\[C(\d+)\]")
_NOT_COVERED = re.compile(r"\[NONE\][\s.!?\u061f]*$")
_MARKER_ONLY = re.compile(r"^(?:\[C\d+\]\s*)+[.!?\u061f]*$")
# A full stop followed by a digit is not treated as the end of a sentence, so that "see p. 12"
# stays in one piece. `!`, `?` and the Arabic question mark always end a sentence.
_SENTENCE_END = re.compile(r"(?<=[!?\u061f])\s+|(?<=\.)\s+(?!\d)")
_LIST_NUMBER = re.compile(r"(?m)^\s*\d{1,3}[.)]\s+")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_NOT_A_NUMBER = re.compile(r"\[C\d+\]|\[NONE\]")
_WARNING_PREVIEW = 80


def normalise_digits(text: str) -> str:
    """Latin digits for digits of any script, and `.` and `,` for the Arabic decimal and
    thousands separators, so a number reads the same in the answer and in the passage."""
    out = []
    for char in text:
        digit = unicodedata.decimal(char, None)
        if digit is not None:
            out.append(str(digit))
        elif char == "\u066b":
            out.append(".")
        elif char == "\u066c":
            out.append(",")
        else:
            out.append(char)
    return "".join(out)


def _plain(number: str) -> str:
    """`6.00` -> `6`, `0.50` -> `0.5`, `100` -> `100` (not `1E+2`)."""
    return format(Decimal(number).normalize(), "f")


def _thousands_groups(parts: list[str]) -> bool:
    """True for `1,234` or `12,345,678`: a first group of one to three digits (no leading zero)
    followed only by groups of exactly three."""
    first, rest = parts[0], parts[1:]
    return 1 <= len(first) <= 3 and not first.startswith("0") and all(len(p) == 3 for p in rest)


def _canonical(token: str) -> list[str]:
    """The number or numbers written as `token` (digits with `.` or `,` between them)."""
    dots, commas = token.count("."), token.count(",")
    if dots >= 2 and not commas:
        return [token]  # a section or version number such as 2.2.5
    if dots and commas:
        decimal = "." if token.rfind(".") > token.rfind(",") else ","
        thousands = "," if decimal == "." else "."
        return [_plain(token.replace(thousands, "").replace(decimal, "."))]
    if commas:
        parts = token.split(",")
        if _thousands_groups(parts):
            return [_plain("".join(parts))]
        if commas == 1:
            return [_plain(token.replace(",", "."))]
        return [n for part in parts for n in _canonical(part)]  # "1,2,3" is a list
    return [_plain(token)]


def _numbers(text: str, strip_list_numbers: bool) -> set[str]:
    text = _NOT_A_NUMBER.sub(" ", normalise_digits(text))
    if strip_list_numbers:
        text = _LIST_NUMBER.sub("", text)
    return {n for token in _NUMBER.findall(text) for n in _canonical(token)}


def extract_numbers(text: str) -> set[str]:
    """The numbers in `text`, in one spelling: Latin digits, `.` for the decimal point, no
    thousands separator, no trailing zeros. Markers such as `[C1]` and list numbering such as
    `1.` at the start of a line are not numbers; `2.2.5` stays as written.

    A comma followed by exactly three digits after one to three digits (and no leading zero) is
    a thousands separator; any other comma between digits is a decimal point. A point that
    separates thousands in German (`1.500`) is read as a decimal point, and a thousands group
    separated by a space (`1 500`) as two numbers: both are known limits.
    """
    return _numbers(text, strip_list_numbers=True)


def _allowed_numbers(hit: Hit, documents: Mapping[str, DocumentSpec]) -> set[str]:
    """Numbers a sentence may use when it cites `hit`: those in the passage, its section heading,
    its document's name, and its page number (all four are shown to the model)."""
    chunk = hit.chunk
    spec = documents.get(chunk.doc_id)
    names = f"{spec.title} {spec.short_title}" if spec else chunk.doc_id
    return _numbers(f"{chunk.text} {chunk.heading} {names} {chunk.page}", strip_list_numbers=False)


def _sentences(answer: str) -> list[str]:
    pieces: list[str] = []
    for line in answer.splitlines():
        for piece in _SENTENCE_END.split(line):
            piece = piece.strip()
            if not piece:
                continue
            if pieces and _MARKER_ONLY.match(piece):
                pieces[-1] = f"{pieces[-1]} {piece}"  # "... 2 kg. [C1]": the marker belongs to it
            else:
                pieces.append(piece)
    return pieces


def extract_markers(answer: str) -> list[int]:
    """The passage numbers cited in `answer` (`[C2]` gives 2), in order of first use."""
    seen: list[int] = []
    for number in _MARKER.findall(answer):
        if int(number) not in seen:
            seen.append(int(number))
    return seen


def _number_order(number: str) -> list[int]:
    return [int(part) if part.isdigit() else 0 for part in number.split(".")]


def check_answer(
    answer: str, hits: Sequence[Hit], documents: Mapping[str, DocumentSpec]
) -> list[str]:
    """Warnings about `answer`, which was written from `hits` (passage `n` is marked `[Cn]`)."""
    warnings: list[str] = []

    def warn(message: str) -> None:
        if message not in warnings:
            warnings.append(message)

    for sentence in _sentences(answer):
        if not any(char.isalnum() for char in sentence):
            continue
        marked = [int(n) for n in _MARKER.findall(sentence)]
        for n in marked:
            if not 1 <= n <= len(hits):
                warn(f"unknown_marker:C{n}")
        if _NOT_COVERED.search(sentence) or sentence.endswith(":"):
            continue
        if not marked:
            preview = sentence[:_WARNING_PREVIEW] + (
                "…" if len(sentence) > _WARNING_PREVIEW else ""
            )
            warn(f"uncited_sentence:{preview}")
            continue
        cited = sorted({n for n in marked if 1 <= n <= len(hits)})
        if not cited:
            continue
        allowed: set[str] = set()
        for n in cited:
            allowed |= _allowed_numbers(hits[n - 1], documents)
        for number in sorted(extract_numbers(sentence) - allowed, key=_number_order):
            warn(f"number_not_in_sources:{number}")
    return warnings
