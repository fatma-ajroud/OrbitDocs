"""The `orbitdocs` command line."""

from pathlib import Path
from typing import Annotated

import typer

from orbitdocs.corpus import ManifestError
from orbitdocs.ingest import ingest_corpus
from orbitdocs.ingest.report import format_report, write_report
from orbitdocs.settings import Settings

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Ask questions of CubeSat PDFs.")

REPORT_NAME = "ingest_report.json"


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
    """Read the PDFs, split them into passages and print a report."""
    if not skip_index:
        typer.echo(
            "Indexing is not available yet in this version: run `orbitdocs build --skip-index`.",
            err=True,
        )
        raise typer.Exit(2)
    settings = Settings.from_env()
    try:
        _, report = ingest_corpus(settings, only=only)
    except ManifestError as error:  # before ValueError: a ManifestError is a kind of ValueError
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from error
    except ValueError as error:  # an unknown --only id
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error
    report_path: Path = settings.processed_dir / REPORT_NAME
    write_report(report, report_path)
    typer.echo(format_report(report))
    typer.echo(f"\nReport written to {report_path}")
    if any(doc.error for doc in report.docs):
        typer.echo("Some documents could not be read; see the ERROR lines above.", err=True)
        raise typer.Exit(1)
