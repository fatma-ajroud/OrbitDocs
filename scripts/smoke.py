"""Eight example questions through the real models, to read. This is not a benchmark.

Run it after `orbitdocs build`, with Ollama running and the model pulled:

    python scripts/smoke.py

It asks, in each of English, French, Spanish and German, one question the documents answer and one
they do not, and prints what comes back: the answer, whether the system refused, the sources, any
warning, and the time each stage took. Nothing is scored. A person reads the output and decides
whether it is what the documents say.

How the questions were chosen:
- Answerable: the maximum mass of a 1U CubeSat. The CubeSat Design Specification states it in
  Table 1 on page 12 (2.00 kg), so a good answer cites CDS Rev 14.1, page 12.
- Out of scope: the warranty period vendors offer for CubeSat components. A text search over all
  1,624 passages finds no warranty terms (the word appears only as the verb "warrant", in three
  unrelated passages), so a good reply says the documents do not answer it.

The Spanish and German wording has not been reviewed by a native speaker.
"""

import sys
from collections.abc import Callable
from typing import Protocol

import typer

from orbitdocs.cli import format_answer, format_timings, open_service, use_utf8_output
from orbitdocs.pipeline import Answer
from orbitdocs.settings import Settings

# (language, kind, question)
QUESTIONS: list[tuple[str, str, str]] = [
    ("en", "answerable", "What is the maximum mass of a 1U CubeSat?"),
    ("en", "out_of_scope", "What warranty period do CubeSat component vendors offer?"),
    ("fr", "answerable", "Quelle est la masse maximale d'un CubeSat 1U ?"),
    (
        "fr",
        "out_of_scope",
        "Quelle durée de garantie les fabricants de composants pour CubeSat offrent-ils ?",
    ),
    ("es", "answerable", "¿Cuál es la masa máxima de un CubeSat de 1U?"),
    (
        "es",
        "out_of_scope",
        "¿Qué periodo de garantía ofrecen los fabricantes de componentes para CubeSat?",
    ),
    ("de", "answerable", "Wie hoch ist die maximale Masse eines 1U-CubeSats?"),
    (
        "de",
        "out_of_scope",
        "Welche Garantiezeit bieten die Hersteller von CubeSat-Komponenten?",
    ),
]


class Asking(Protocol):
    def ask(self, question: str) -> Answer: ...


def run(service: Asking, titles: dict[str, str], write: Callable[[str], None] = print) -> None:
    """Ask every question in order and write what came back."""
    for number, (language, kind, question) in enumerate(QUESTIONS, start=1):
        answer = service.ask(question)
        write(f"=== {number}/{len(QUESTIONS)} {language} {kind} ===")
        write(f"Question: {question}")
        write(f"abstained: {'yes' if answer.abstained else 'no'}")
        write(format_answer(answer, titles))
        timings = format_timings(answer.timings, answer)
        if timings:
            write(timings)
        write("")


def main() -> int:
    use_utf8_output(sys.stdout, sys.stderr)
    service = None
    try:
        service = open_service(Settings.from_env())
    except typer.Exit as stop:  # open_service has already printed what to fix
        return stop.exit_code
    except ValueError as error:  # a setting that cannot be used
        print(f"Error: {error}", file=sys.stderr)
        return 2
    titles = {doc_id: spec.short_title for doc_id, spec in service.documents.items()}
    try:
        run(service, titles)
    finally:
        service.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
