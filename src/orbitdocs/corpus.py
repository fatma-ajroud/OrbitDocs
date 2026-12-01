"""Read `config/corpus.toml`, the list of documents the assistant answers from.

Everything specific to one document lives in that file, so adding a document is a file edit and
not a code change. The file is edited by hand, so every error names the document and the key:
a typo there is the likely failure.
"""

import re
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from orbitdocs.types import DocumentSpec


class ManifestError(ValueError):
    """The manifest, or a page range in it, is not usable."""


_REQUIRED = ("id", "title", "short_title", "file")
_OPTIONAL = ("language", "source_url", "license", "skip_pages")
# Ids appear in URLs (`/api/documents/<id>/...`), so they stay URL-safe.
_ID = re.compile(r"[A-Za-z0-9_-]+")
_RANGE = re.compile(r"(\d+)(?:-(\d+))?")


def parse_page_ranges(items: Sequence[str]) -> frozenset[int]:
    """Expand items such as `"1-4"` and `"9"` into a set of 1-based page numbers."""
    pages: set[int] = set()
    for raw in items:
        item = raw.strip()
        match = _RANGE.fullmatch(item)
        if match is None:
            raise ManifestError(
                f"bad page range {item!r}: use a page number like 9 or a range like 1-4"
            )
        first = int(match[1])
        last = int(match[2]) if match[2] else first
        if first < 1 or last < first:
            raise ManifestError(
                f"bad page range {item!r}: pages start at 1 and a range must go upwards"
            )
        pages.update(range(first, last + 1))
    return frozenset(pages)


def load_manifest(path: Path) -> list[DocumentSpec]:
    """Load every document in the manifest, or raise `ManifestError` naming what is wrong."""
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError:
        raise ManifestError(f"manifest not found: {path}") from None
    except tomllib.TOMLDecodeError as error:
        raise ManifestError(f"{path.name} is not valid TOML: {error}") from error

    tables = data.get("documents")
    if not isinstance(tables, list) or not tables:
        raise ManifestError(f"{path.name} has no [[documents]] tables")

    specs: list[DocumentSpec] = []
    seen: set[str] = set()
    for index, table in enumerate(tables, start=1):
        spec = _parse_document(table, index)
        if spec.id in seen:
            raise ManifestError(f"duplicate document id {spec.id!r}")
        seen.add(spec.id)
        specs.append(spec)
    return specs


def _parse_document(table: object, index: int) -> DocumentSpec:
    if not isinstance(table, dict):
        raise ManifestError(f"document #{index}: expected a [[documents]] table")
    name = table.get("id")
    label = repr(name) if isinstance(name, str) else f"#{index}"

    missing = [key for key in _REQUIRED if key not in table]
    if missing:
        raise ManifestError(
            f"document {label}: missing required key(s) {', '.join(map(repr, missing))}"
        )
    unknown = sorted(set(table) - set(_REQUIRED) - set(_OPTIONAL))
    if unknown:
        raise ManifestError(
            f"document {label}: unknown key(s) {', '.join(map(repr, unknown))}; "
            f"the keys allowed are {', '.join(_REQUIRED + _OPTIONAL)}"
        )

    doc_id = _text(table, "id", label)
    if _ID.fullmatch(doc_id) is None:
        raise ManifestError(
            f"document {label}: id may only use letters, digits, '-' and '_' (it appears in URLs)"
        )
    try:
        skip_pages = parse_page_ranges([str(item) for item in _pages_list(table, label)])
    except ManifestError as error:
        raise ManifestError(f"document {label}: {error}") from error

    return DocumentSpec(
        id=doc_id,
        title=_text(table, "title", label),
        short_title=_text(table, "short_title", label),
        file=_text(table, "file", label),
        language=_text(table, "language", label) if "language" in table else "en",
        source_url=_text(table, "source_url", label) if "source_url" in table else None,
        license=_text(table, "license", label) if "license" in table else None,
        skip_pages=skip_pages,
    )


def _text(table: dict[str, Any], key: str, label: str) -> str:
    value = table[key]
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"document {label}: {key!r} must be non-empty text")
    return value.strip()


def _pages_list(table: dict[str, Any], label: str) -> list[Any]:
    value = table.get("skip_pages", [])
    if not isinstance(value, list):
        raise ManifestError(f'document {label}: \'skip_pages\' must be a list such as ["1-4", "9"]')
    return value
