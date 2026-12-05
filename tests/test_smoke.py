"""`scripts/smoke.py`: eight example questions to read, not a benchmark.

The real run needs the built index and Ollama, so it is done by hand. These tests cover what does
not: that importing the script does nothing, that the questions are the ones promised (an answerable
and an out-of-scope question in each of four languages), and what a run prints.
"""

import importlib.util
from collections.abc import Collection
from pathlib import Path
from types import ModuleType

import pytest

from orbitdocs.pipeline import Answer, Citation
from orbitdocs.types import Chunk, Hit

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "smoke.py"
CHUNK = Chunk("cds-12", "cds", 12, "", "table", "en", "1U | 2.00 kg")


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("smoke_under_test", SCRIPT)
    assert spec and spec.loader, f"{SCRIPT} is missing"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ScriptedService:
    """Answers the first question of each language and refuses the other, as a stand-in."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def ask(self, question: str, doc_ids: Collection[str] | None = None) -> Answer:
        self.asked.append(question)
        if len(self.asked) % 2 == 1:
            return Answer("It is 2 kg [C1].", False, False, [], [Citation("C1", CHUNK)], [])
        return Answer("Not in the documents.", True, False, [], [], [Hit(CHUNK, 0.05)])


def test_importing_the_script_prints_nothing_and_asks_nothing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    load_script()
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_there_is_one_answerable_and_one_out_of_scope_question_in_each_of_four_languages() -> None:
    questions = load_script().QUESTIONS
    assert len(questions) == 8
    assert {(language, kind) for language, kind, _ in questions} == {
        (language, kind)
        for language in ("en", "fr", "es", "de")
        for kind in ("answerable", "out_of_scope")
    }
    assert len({text for _, _, text in questions}) == 8
    assert all(text.strip().endswith("?") for _, _, text in questions)


def test_a_run_asks_every_question_in_order_and_prints_what_a_reader_needs() -> None:
    module = load_script()
    service = ScriptedService()
    lines: list[str] = []
    module.run(service, {"cds": "CDS Rev 14.1"}, lines.append)
    assert service.asked == [text for _, _, text in module.QUESTIONS]
    printed = "\n".join(lines)
    for number, (language, kind, text) in enumerate(module.QUESTIONS, start=1):
        assert f"{number}/8 {language} {kind}" in printed
        assert text in printed
    assert "abstained: no" in printed and "abstained: yes" in printed
    assert "[C1] CDS Rev 14.1, p. 12" in printed
    assert "Closest passages (not an answer)" in printed


def test_main_reports_a_missing_index_and_exits_with_an_error_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ORBITDOCS_ROOT", str(tmp_path))
    assert load_script().main() == 1
    assert "Error:" in capsys.readouterr().err
