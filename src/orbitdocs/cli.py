"""The `orbitdocs` command line."""

import time
from pathlib import Path
from typing import Annotated

import typer

from orbitdocs.corpus import ManifestError
from orbitdocs.embed import embedding_text, make_embedder
from orbitdocs.ingest import ingest_corpus
from orbitdocs.ingest.report import format_report, write_report
from orbitdocs.settings import Settings
from orbitdocs.store import IndexLockedError, IndexMeta, VectorStore, fingerprint

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Ask questions of CubeSat PDFs.")

REPORT_NAME = "ingest_report.json"
EMBED_BATCH = 64  # texts embedded per step, so the progress bar moves


def fail(message: str, code: int = 1) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(code)


@app.callback()
def main() -> None:
    """Ask questions of CubeSat PDFs."""


@app.command()
def build(
    only: Annotated[
        list[str] | None,
        typer.Option("--only", help="Read only this document id (repeatable). Needs --skip-index."),
    ] = None,
    skip_index: Annotated[
        bool, typer.Option("--skip-index", help="Read and chunk the PDFs but do not index them.")
    ] = False,
) -> None:
    """Read the PDFs, split them into passages, print a report, and build the search index."""
    if only and not skip_index:
        raise fail(
            "--only needs --skip-index: an index built from some of the documents would answer "
            "as if the others did not exist.",
            2,
        )
    settings = Settings.from_env()
    try:
        embedder = None if skip_index else make_embedder(settings)  # fail early on a bad name
    except ValueError as error:
        raise fail(str(error), 2) from error
    try:
        chunks, report = ingest_corpus(settings, only=only)
    except ManifestError as error:  # before ValueError: a ManifestError is a kind of ValueError
        raise fail(str(error)) from error
    except ValueError as error:  # an unknown --only id
        raise fail(str(error), 2) from error
    report_path: Path = settings.processed_dir / REPORT_NAME
    write_report(report, report_path)
    typer.echo(format_report(report))
    typer.echo(f"\nReport written to {report_path}")
    if any(doc.error for doc in report.docs):
        raise fail(
            "some documents could not be read (see the ERROR lines above)"
            + ("." if skip_index else "; the index was not built."),
        )
    if embedder is None:
        return
    if not chunks:
        raise fail("the PDFs have no text to index (are they scans?).")

    try:
        store = VectorStore(settings.index_dir)
    except IndexLockedError as error:
        raise fail(str(error)) from error
    try:
        started = time.perf_counter()
        texts = [embedding_text(chunk) for chunk in chunks]
        vectors: list[list[float]] = []
        try:
            with typer.progressbar(length=len(texts), label="Embedding") as bar:
                for start in range(0, len(texts), EMBED_BATCH):
                    batch = texts[start : start + EMBED_BATCH]
                    vectors.extend(embedder.embed(batch))
                    bar.update(len(batch))
        except RuntimeError as error:  # e.g. the embedding library is not installed
            raise fail(str(error)) from error
        store.recreate(embedder.dim)
        meta = IndexMeta(embedder.name, embedder.dim, fingerprint(chunks), len(chunks))
        store.index(chunks, vectors, meta)
    finally:
        store.close()
    elapsed = time.perf_counter() - started
    typer.echo(f"Indexed {len(chunks)} chunks with {embedder.name} in {elapsed:.0f} s.")
