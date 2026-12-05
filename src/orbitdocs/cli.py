"""The `orbitdocs` command line."""

import re
import sys
import time
from pathlib import Path
from typing import Annotated, Any

import typer

from orbitdocs.corpus import ManifestError, load_manifest
from orbitdocs.doctor import run_checks
from orbitdocs.embed import embedding_text, make_embedder
from orbitdocs.generate.llm import OpenAICompatClient
from orbitdocs.ingest import ingest_corpus
from orbitdocs.ingest.report import format_report, write_report
from orbitdocs.pipeline import Answer, RAGService, build_service
from orbitdocs.retrieve import RetrievalResult, Retriever, make_reranker
from orbitdocs.settings import Settings
from orbitdocs.store import (
    IndexLockedError,
    IndexMeta,
    IndexMismatchError,
    VectorStore,
    fingerprint,
)
from orbitdocs.types import Hit

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Ask questions of CubeSat PDFs.")

REPORT_NAME = "ingest_report.json"
EMBED_BATCH = 64  # texts embedded per step, so the progress bar moves


def fail(message: str, code: int = 1) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(code)


def load_settings() -> Settings:
    """The settings, or a usage error naming the setting that cannot be used."""
    try:
        return Settings.from_env()
    except ValueError as error:
        raise fail(str(error), 2) from error


def open_service(settings: Settings) -> RAGService:
    """The service over the built index, or an error naming what to fix."""
    try:
        return build_service(settings)
    except ManifestError as error:  # before ValueError: a ManifestError is a kind of ValueError
        raise fail(str(error)) from error
    except ValueError as error:  # an unknown embedder or reranker name
        raise fail(str(error), 2) from error
    except (IndexMismatchError, IndexLockedError, RuntimeError) as error:
        raise fail(str(error)) from error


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
    settings = load_settings()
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
    repeat: Annotated[
        int,
        typer.Option(
            "--repeat",
            min=1,
            help="Search this many times and time each run: the first includes loading the "
            "models, the others show the search alone.",
        ),
    ] = 1,
) -> None:
    """Find the passages that best match a question (no answer is written, no model is asked)."""
    if not question.strip():
        raise fail("the question is empty.", 2)
    settings = load_settings()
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
    runs: list[RetrievalResult] = []
    try:
        for _ in range(repeat):
            runs.append(retriever.retrieve_detailed(question, doc or None))
    except (IndexMismatchError, RuntimeError) as error:
        raise fail(str(error)) from error
    finally:
        store.close()
    typer.echo(format_search(runs[-1], titles))
    if repeat == 1:
        typer.echo(format_timings(runs[0].timings), err=True)
    else:
        for number, run in enumerate(runs, start=1):
            typer.echo(f"run {number}: {_timing_words(run.timings)}", err=True)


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


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="The question, in any language.")],
    doc: Annotated[
        list[str] | None,
        typer.Option("--doc", help="Use only this document id (repeatable)."),
    ] = None,
) -> None:
    """Answer a question from the documents, with citations (or say they do not contain it)."""
    if not question.strip():
        raise fail("the question is empty.", 2)
    settings = load_settings()
    service = open_service(settings)
    titles = {doc_id: spec.short_title for doc_id, spec in service.documents.items()}
    if settings.embedder == "bge-m3" or settings.reranker == "bge-reranker-v2-m3":
        typer.echo(
            "Loading the models, then asking the local model: on a CPU the first question can "
            "take a few minutes.",
            err=True,
        )
    try:
        answer = service.ask(question, doc or None)
    except ValueError as error:  # an over-long question or an unknown document id
        raise fail(str(error), 2) from error
    except (IndexMismatchError, RuntimeError) as error:
        raise fail(str(error)) from error
    finally:
        service.close()
    typer.echo(format_answer(answer, titles))
    typer.echo(format_timings(answer.timings, answer), err=True)


LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


@app.command()
def serve() -> None:
    """Start the web page and its API on this computer (host and port are settings)."""
    import uvicorn  # only this command needs it

    from orbitdocs.api import create_app

    settings = load_settings()
    service = open_service(settings)
    try:
        typer.echo(f"Serving on http://{settings.host}:{settings.port} (Ctrl+C to stop).")
        typer.echo(
            "The first question loads the models and can take a few minutes; the page and the "
            "documents open at once."
        )
        if settings.host not in LOOPBACK_HOSTS:
            typer.echo(
                f"Warning: {settings.host} is open to other computers on the network, and "
                "there is no login.",
                err=True,
            )
        uvicorn.run(create_app(service, settings), host=settings.host, port=settings.port)
    finally:
        service.close()


@app.command()
def doctor() -> None:
    """Check that the PDFs, the index and the model are in place, and say how to fix what is not."""
    settings = load_settings()
    llm = OpenAICompatClient(
        settings.llm_base_url,
        settings.llm_api_key,
        settings.llm_model,
        timeout=settings.llm_timeout_s,
        max_tokens=8,  # the question is "reply with one word": no need to wait for more
    )
    checks = run_checks(settings, llm)
    for check in checks:
        detail = f": {check.detail}" if check.detail else ""
        typer.echo(f"{'[ ok ]' if check.ok else '[FAIL]'} {check.name}{detail}")
        if check.fix:
            typer.echo(f"       fix: {check.fix}")
    if not all(check.ok for check in checks):
        raise typer.Exit(1)


_CHECK_CODES = ("unknown_marker", "uncited_sentence", "number_not_in_sources")


def describe_warning(code: str) -> str:
    """A warning code from the pipeline, in words."""
    kind, _, detail = code.partition(":")
    if kind == "unknown_marker":
        return f"the answer cites [{detail}], but no such passage was given to the model"
    if kind == "uncited_sentence":
        return f'a sentence has no citation: "{detail}"'
    if kind == "number_not_in_sources":
        return f"the number {detail} does not appear in the passages it cites"
    if kind == "model_unavailable":
        return "the model could not be reached (is Ollama running? `orbitdocs doctor` checks it)"
    if kind == "bad_reply":
        return "the model's reply could not be read, even after asking again"
    if kind == "prompt_near_window_limit":
        return (
            "the prompt nearly filled the model's reading window, so part of it may have been "
            "cut off (see ORBITDOCS_LLM_CONTEXT_TOKENS in .env.example)"
        )
    return code


def _passages(heading: str, hits: list[Hit], titles: dict[str, str]) -> list[str]:
    if not hits:
        return []
    lines = ["", heading]
    for number, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        text = " ".join(chunk.text.split())
        preview = text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS].rstrip() + "…"
        title = titles.get(chunk.doc_id, chunk.doc_id)
        lines.append(f"  {number}. {title}, p. {chunk.page}  (score {hit.score:.2f})  {preview}")
    return lines


# The model ends a sentence the passages do not cover with this marker; the page hides it, so
# the terminal does too.
_NOT_COVERED_MARK = re.compile(r"\s*\[NONE\]")


def format_answer(answer: Answer, titles: dict[str, str]) -> str:
    """The answer for a terminal: the text, then its sources, then anything to check."""
    lines: list[str] = []
    if answer.search_only:
        reason = describe_warning(answer.warnings[0]) if answer.warnings else "the model failed"
        lines.append(f"No answer was written: {reason}.")
        lines.extend(_passages("Closest passages", answer.hits, titles))
        return "\n".join(lines)
    lines.append(_NOT_COVERED_MARK.sub("", answer.text))
    if answer.abstained:
        lines.extend(_passages("Closest passages (not an answer)", answer.hits, titles))
    elif answer.citations:
        lines.extend(["", "Sources"])
        for citation in answer.citations:
            chunk = citation.chunk
            title = titles.get(chunk.doc_id, chunk.doc_id)
            lines.append(f"  [{citation.marker}] {title}, p. {chunk.page}")
    checks = [w for w in answer.warnings if w.partition(":")[0] in _CHECK_CODES]
    notes = [w for w in answer.warnings if w not in checks]
    if checks:
        lines.extend(["", "Check against the sources:"])
        lines.extend(f"  - {describe_warning(code)}" for code in checks)
    if notes:
        lines.extend(["", "Notes:"])
        lines.extend(f"  - {describe_warning(code)}" for code in notes)
    return "\n".join(lines)


_STAGES = ("embed", "search", "rerank", "model")


def _timing_words(timings: dict[str, float]) -> str:
    return ", ".join(f"{stage} {timings[stage]:.1f} s" for stage in _STAGES if stage in timings)


def format_timings(timings: dict[str, float], answer: Answer | None = None) -> str:
    """One line: seconds per stage, and how big the prompt was when the model reported it. In a
    fresh process the first run includes loading the models."""
    parts = [_timing_words(timings)] if timings else []
    if answer is not None and answer.prompt_tokens:
        per_token = answer.prompt_chars / answer.prompt_tokens
        parts.append(
            f"prompt: {answer.prompt_tokens} tokens, {answer.prompt_chars} characters "
            f"({per_token:.2f} characters per token)"
        )
    return "time: " + "; ".join(parts) if parts else ""
