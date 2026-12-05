"""Settings come from ORBITDOCS_* variables, with an optional `.env` file below them."""

from pathlib import Path

import pytest

from orbitdocs.settings import Settings


@pytest.fixture(autouse=True)
def empty_working_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run each test in an empty folder so a real `.env` in the project is never picked up."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_defaults() -> None:
    s = Settings.from_env({})
    assert s.search_k == 20
    assert s.context_k == 5
    assert s.chunk_max_chars == 1500
    assert s.chunk_min_chars == 300
    assert s.chunk_overlap == 150
    assert s.embedder == "bge-m3"
    assert s.reranker == "bge-reranker-v2-m3"
    assert s.llm_base_url == "http://localhost:11434/v1"
    assert s.llm_api_key == "ollama"
    assert s.llm_model == "gemma3:4b"
    assert s.llm_context_tokens == 4096
    assert s.llm_timeout_s == 300.0
    assert s.host == "127.0.0.1"
    assert s.port == 8000
    assert s.max_question_chars == 2000
    assert s.evidence_floor == 0.10


def test_environment_value_overrides_default() -> None:
    assert Settings.from_env({"ORBITDOCS_SEARCH_K": "7"}).search_k == 7


def test_float_setting_is_parsed() -> None:
    assert Settings.from_env({"ORBITDOCS_EVIDENCE_FLOOR": "0.35"}).evidence_floor == 0.35


def test_non_integer_value_names_the_variable() -> None:
    with pytest.raises(ValueError, match="ORBITDOCS_SEARCH_K"):
        Settings.from_env({"ORBITDOCS_SEARCH_K": "many"})


def test_non_number_floor_names_the_variable() -> None:
    with pytest.raises(ValueError, match="ORBITDOCS_EVIDENCE_FLOOR"):
        Settings.from_env({"ORBITDOCS_EVIDENCE_FLOOR": "low"})


def test_paths_hang_off_the_root(tmp_path: Path) -> None:
    s = Settings.from_env({"ORBITDOCS_ROOT": str(tmp_path / "proj")})
    root = tmp_path / "proj"
    assert s.root == root
    assert s.raw_dir == root / "data" / "raw"
    assert s.processed_dir == root / "data" / "processed"
    assert s.index_dir == root / "data" / "index"
    assert s.cache_dir == root / "data" / "cache"
    assert s.web_dir == root / "web"
    assert s.corpus_path == root / "config" / "corpus.toml"


def test_root_defaults_to_the_current_folder(empty_working_folder: Path) -> None:
    assert Settings.from_env({}).root == empty_working_folder


def test_dotenv_file_is_read(empty_working_folder: Path) -> None:
    (empty_working_folder / ".env").write_text("ORBITDOCS_SEARCH_K=9\n", encoding="utf-8")
    assert Settings.from_env({}).search_k == 9


def test_environment_wins_over_dotenv_file(empty_working_folder: Path) -> None:
    (empty_working_folder / ".env").write_text("ORBITDOCS_SEARCH_K=9\n", encoding="utf-8")
    assert Settings.from_env({"ORBITDOCS_SEARCH_K": "8"}).search_k == 8


def test_dotenv_ignores_comments_blank_lines_and_quotes(empty_working_folder: Path) -> None:
    (empty_working_folder / ".env").write_text(
        "# a comment\n\n  \nORBITDOCS_LLM_MODEL=\"qwen3:8b\"\nORBITDOCS_HOST='0.0.0.0'\n"
        "ORBITDOCS_PORT = 8123\n",
        encoding="utf-8",
    )
    s = Settings.from_env({})
    assert s.llm_model == "qwen3:8b"
    assert s.host == "0.0.0.0"
    assert s.port == 8123


def test_dotenv_is_looked_up_under_the_root_not_the_current_folder(
    empty_working_folder: Path,
) -> None:
    other = empty_working_folder / "elsewhere"
    other.mkdir()
    (other / ".env").write_text("ORBITDOCS_SEARCH_K=11\n", encoding="utf-8")
    assert Settings.from_env({"ORBITDOCS_ROOT": str(other)}).search_k == 11


def test_a_missing_dotenv_file_is_fine() -> None:
    assert Settings.from_env({}).search_k == 20


@pytest.mark.parametrize(
    ("overrides", "variable"),
    [
        ({"ORBITDOCS_CHUNK_OVERLAP": "1500"}, "ORBITDOCS_CHUNK_OVERLAP"),
        ({"ORBITDOCS_CHUNK_MIN_CHARS": "2000"}, "ORBITDOCS_CHUNK_MIN_CHARS"),
        ({"ORBITDOCS_CONTEXT_K": "30"}, "ORBITDOCS_CONTEXT_K"),
        ({"ORBITDOCS_SEARCH_K": "0"}, "ORBITDOCS_SEARCH_K"),
        ({"ORBITDOCS_LLM_CONTEXT_TOKENS": "1000"}, "ORBITDOCS_LLM_CONTEXT_TOKENS"),
        ({"ORBITDOCS_LLM_TIMEOUT_S": "0"}, "ORBITDOCS_LLM_TIMEOUT_S"),
    ],
)
def test_inconsistent_values_are_rejected_with_the_variable_named(
    overrides: dict[str, str], variable: str
) -> None:
    with pytest.raises(ValueError, match=variable):
        Settings.from_env(overrides)
