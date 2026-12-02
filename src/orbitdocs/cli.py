"""The `orbitdocs` command line."""

import sys
import time
from pathlib import Path
from typing import Annotated, Any

import typer

from orbitdocs.corpus import ManifestError, load_manifest
from orbitdocs.embed import embedding_text, make_embedder
from orbitdocs.ingest import ingest_corpus
from orbitdocs.ingest.report import format_report, write_report
from orbitdocs.retrieve import RetrievalResult, Retriever, make_reranker
from orbitdocs.settings import Settings
from orbitdocs.store import (
    IndexLockedError,
    IndexMeta,
    IndexMismatchError,
    VectorStore,
    fingerprint,
)

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Ask questions of CubeSat PDFs.")

REPORT_NAME = "ingest_report.json"
EMBED_BATCH = 64  # texts embedded per step, so the progress bar moves


def fail(message: str, code: int = 1) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(code)


def use_utf8_output(*streams: Any) -> None:
    """Write UTF-8 to a pipe or file instead of the console's legacy code page (on Windows that
    page turns an apostrophe into a block and fails on characters it lacks). A terminal keeps
    its own encoding, which it displays correctly."""
    for stream in streams or (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8")


@app.callback()
def main() -> None:
    """Ask questions of CubeSat PDFs."""
    use_utf8_output()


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
        try:
            store.recreate(embedder.dim)
        except IndexLockedError as error:
            raise fail(str(error)) from error
        meta = IndexMeta(embedder.name, embedder.dim, fingerprint(chunks), len(chunks))
        store.index(chunks, vectors, meta)
    finally:
        store.close()
    elapsed = time.perf_counter() - started
    typer.echo(f"Indexed {len(chunks)} chunks with {embedder.name} in {elapsed:.0f} s.")


PREVIEW_CHARS = 100
TITLE_WIDTH = 24


@app.command()
def search(
    question: Annotated[str, typer.Argument(help="The question, in any language.")],
    doc: Annotated[
        list[str] | None,
        typer.Option("--doc", help="Search only this document id (repeatable)."),
    ] = None,
    top: Annotated[
        int | None,
        typer.Option(
            "--top", min=1, help="How many passages to show (default: the context_k setting)."
        ),
    ] = None,
) -> None:
    """Find the passages that best match a question (no answer is written, no model is asked)."""
    if not question.strip():
        raise fail("the question is empty.", 2)
    settings = Settings.from_env()
    try:
        titles = {spec.id: spec.short_title for spec in load_manifest(settings.corpus_path)}
    except ManifestError as error:
        raise fail(str(error)) from error
    unknown = sorted(set(doc or []) - titles.keys())
    if unknown:
        raise fail(
            f"unknown document id(s): {', '.join(map(repr, unknown))}. "
            f"Choose from: {', '.join(titles)}.",
            2,
        )
    try:
        embedder = make_embedder(settings)
        reranker = make_reranker(settings)
    except ValueError as error:
        raise fail(str(error), 2) from error
    if not settings.index_dir.exists():  # opening it would create an empty one
        raise fail("There is no index yet. Run `orbitdocs build` to create it.")
    try:
        store = VectorStore(settings.index_dir)
    except IndexLockedError as error:
        raise fail(str(error)) from error

    shown = top or settings.context_k
    retriever = Retriever(
        embedder, store, reranker, search_k=max(settings.search_k, shown), context_k=shown
    )
    if embedder.name == "bge-m3" or reranker.name == "bge-reranker-v2-m3":
        typer.echo("Loading the models: the first search takes a while.", err=True)
    try:
        result = retriever.retrieve_detailed(question, doc or None)
    except (IndexMismatchError, RuntimeError) as error:
        raise fail(str(error)) from error
    finally:
        store.close()
    typer.echo(format_search(result, titles))


def format_search(result: RetrievalResult, titles: dict[str, str]) -> str:
    """A table of the reranked passages: where they are, and how each stage ranked them."""
    if not result.reranked:
        return "No passages found."
    dense_rank = {hit.chunk.id: rank for rank, hit in enumerate(result.dense, start=1)}
    head = (
        f"{'rank':<5}{'document':<{TITLE_WIDTH + 2}}{'page':>4}  {'dense':>5}  {'rerank':>6}  "
        "passage"
    )
    lines = [head, "-" * len(head)]
    for rank, hit in enumerate(result.reranked, start=1):
        chunk = hit.chunk
        title = titles.get(chunk.doc_id, chunk.doc_id)[:TITLE_WIDTH]
        text = " ".join(chunk.text.split())
        preview = text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS].rstrip() + "…"
        lines.append(
            f"{rank:<5}{title:<{TITLE_WIDTH + 2}}{chunk.page:>4}  {dense_rank[chunk.id]:>5}  "
            f"{hit.score:>6.2f}  {preview}"
        )
    return "\n".join(lines)
