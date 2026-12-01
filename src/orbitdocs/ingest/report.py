"""The build report: what ingestion read, kept and dropped, per document.

It exists so a bad extraction is visible: a document that yields few chunks, a page with no text
layer, or a file that could not be read shows up here instead of silently weakening the index.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self


@dataclass
class DocStats:
    doc_id: str
    pages_read: int
    pages_skipped: int
    chunks: int
    tables: int  # how many of the chunks are tables
    duplicates_dropped: int
    len_min: int  # chunk text lengths, in characters
    len_median: int
    len_max: int
    flagged_pages: list[int]  # pages with almost no text: probably scans, which are not read
    error: str | None = None

    @classmethod
    def failed(cls, doc_id: str, error: str) -> Self:
        return cls(doc_id, 0, 0, 0, 0, 0, 0, 0, 0, [], error)


@dataclass
class IngestReport:
    docs: list[DocStats]


def write_report(report: IngestReport, path: Path) -> None:
    """Write the report as JSON, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"documents": [asdict(doc) for doc in report.docs]}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def format_report(report: IngestReport) -> str:
    """A fixed-width table, one row per document, with any error under its row."""
    width = max([len(doc.doc_id) for doc in report.docs] + [8])
    head = (
        f"{'document':<{width}} {'pages':>5} {'skipped':>7} {'chunks':>6} {'tables':>6} "
        f"{'dupes':>5} {'len min/median/max':>20}  flagged pages"
    )
    lines = [head, "-" * len(head)]
    for doc in report.docs:
        lengths = f"{doc.len_min}/{doc.len_median}/{doc.len_max}"
        flagged = ",".join(map(str, doc.flagged_pages)) or "-"
        lines.append(
            f"{doc.doc_id:<{width}} {doc.pages_read:>5} {doc.pages_skipped:>7} {doc.chunks:>6} "
            f"{doc.tables:>6} {doc.duplicates_dropped:>5} {lengths:>20}  {flagged}"
        )
        if doc.error:
            lines.append(f"  ERROR: {doc.error}")
    lines.append("-" * len(head))
    lines.append(
        f"{'total':<{width}} {sum(d.pages_read for d in report.docs):>5} "
        f"{sum(d.pages_skipped for d in report.docs):>7} {sum(d.chunks for d in report.docs):>6} "
        f"{sum(d.tables for d in report.docs):>6} "
        f"{sum(d.duplicates_dropped for d in report.docs):>5}"
    )
    return "\n".join(lines)
