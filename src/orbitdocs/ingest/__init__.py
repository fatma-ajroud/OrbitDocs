"""Turning the source PDFs into passages: extraction, chunking, and the report on both."""

import statistics
from collections.abc import Collection

from orbitdocs.corpus import load_manifest
from orbitdocs.ingest.chunk import chunk_document
from orbitdocs.ingest.extract import ExtractionError, extract_document
from orbitdocs.ingest.report import DocStats, IngestReport
from orbitdocs.settings import Settings
from orbitdocs.types import Chunk


def ingest_corpus(
    settings: Settings, only: Collection[str] | None = None
) -> tuple[list[Chunk], IngestReport]:
    """Read every document in the manifest (or only the ids in `only`) into chunks.

    A document that cannot be read is recorded in the report and the others carry on. A chunk
    whose text is identical (ignoring whitespace) to one already kept is dropped and counted:
    the same boilerplate paragraph would otherwise appear in the index twice.
    """
    specs = load_manifest(settings.corpus_path)
    if only:
        unknown = sorted(set(only) - {spec.id for spec in specs})
        if unknown:
            raise ValueError(f"unknown document id(s): {', '.join(map(repr, unknown))}")
        specs = [spec for spec in specs if spec.id in set(only)]

    chunks: list[Chunk] = []
    stats: list[DocStats] = []
    seen: set[str] = set()
    for spec in specs:
        try:
            extracted = extract_document(settings.raw_dir / spec.file, spec)
        except ExtractionError as error:
            stats.append(DocStats.failed(spec.id, str(error)))
            continue
        kept: list[Chunk] = []
        duplicates = 0
        for chunk in chunk_document(
            extracted,
            spec,
            max_chars=settings.chunk_max_chars,
            min_chars=settings.chunk_min_chars,
            overlap=settings.chunk_overlap,
        ):
            key = " ".join(chunk.text.split())
            if key in seen:
                duplicates += 1
            else:
                seen.add(key)
                kept.append(chunk)
        lengths = [len(chunk.text) for chunk in kept] or [0]
        stats.append(
            DocStats(
                doc_id=spec.id,
                pages_read=extracted.pages_read,
                pages_skipped=extracted.pages_skipped,
                chunks=len(kept),
                tables=sum(1 for chunk in kept if chunk.kind == "table"),
                duplicates_dropped=duplicates,
                len_min=min(lengths),
                len_median=int(statistics.median(lengths)),
                len_max=max(lengths),
                flagged_pages=extracted.flagged_pages,
            )
        )
        chunks.extend(kept)
    return chunks, IngestReport(stats)
