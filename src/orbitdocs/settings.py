"""Every tunable value, read from `ORBITDOCS_*` environment variables.

Order of precedence: a real environment variable wins over a line in `<root>/.env`, which wins
over the default below. No other module hard-codes one of these values.

`ORBITDOCS_ROOT` (the project folder, default: the current folder) can only be set as a real
environment variable: the `.env` file is looked up inside the root, so the root cannot come from it.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Self

_PREFIX = "ORBITDOCS_"
# Room for the fixed instructions, one passage and a short answer; smaller cannot work.
MIN_CONTEXT_TOKENS = 2048


def _env_name(field_name: str) -> str:
    return _PREFIX + field_name.upper()


@dataclass(frozen=True)
class Settings:
    root: Path
    # Models that run on this computer (downloaded from Hugging Face the first time).
    embedder: str = "bge-m3"
    reranker: str = "bge-reranker-v2-m3"
    # Retrieval: passages the vector search returns, and how many the reranker keeps.
    search_k: int = 20
    context_k: int = 5
    # Answer only when the best reranker score (0 to 1) reaches this. Uncalibrated placeholder.
    evidence_floor: float = 0.10
    # Chunking, in characters.
    chunk_max_chars: int = 1500
    chunk_min_chars: int = 300
    chunk_overlap: int = 150
    # The model that writes the answer: any server that speaks the OpenAI chat API (Ollama here).
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "gemma3:4b"  # 3.3 GB, runs on this computer's CPU; chosen on 2 Dec
    llm_api_key: str = "ollama"  # Ollama ignores it, the client library requires one
    # How many tokens the model server reads at once (Ollama's own default is 4096 without a
    # GPU). The prompt is cut to fit; raise this only if the server was set up to match.
    llm_context_tokens: int = 4096
    # Seconds to wait for one model reply. A full prompt on a CPU can take minutes.
    llm_timeout_s: float = 300.0
    # The web server listens on this computer only unless changed.
    host: str = "127.0.0.1"
    port: int = 8000
    max_question_chars: int = 2000

    def __post_init__(self) -> None:
        for name in ("search_k", "context_k", "chunk_max_chars", "chunk_min_chars"):
            if getattr(self, name) < 1:
                raise ValueError(f"{_env_name(name)} must be at least 1")
        if self.llm_context_tokens < MIN_CONTEXT_TOKENS:
            raise ValueError(
                f"{_env_name('llm_context_tokens')} must be at least {MIN_CONTEXT_TOKENS}"
            )
        if self.llm_timeout_s <= 0:
            raise ValueError(f"{_env_name('llm_timeout_s')} must be more than 0")
        if self.max_question_chars < 1:
            raise ValueError(f"{_env_name('max_question_chars')} must be at least 1")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_max_chars:
            raise ValueError(
                f"{_env_name('chunk_overlap')} must be 0 or more and smaller than "
                f"{_env_name('chunk_max_chars')}"
            )
        if self.chunk_min_chars > self.chunk_max_chars:
            raise ValueError(
                f"{_env_name('chunk_min_chars')} must not be larger than "
                f"{_env_name('chunk_max_chars')}"
            )
        if self.context_k > self.search_k:
            raise ValueError(
                f"{_env_name('context_k')} must not be larger than {_env_name('search_k')}"
            )

    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def index_dir(self) -> Path:
        return self.root / "data" / "index"

    @property
    def cache_dir(self) -> Path:
        return self.root / "data" / "cache"

    @property
    def web_dir(self) -> Path:
        return self.root / "web"

    @property
    def corpus_path(self) -> Path:
        return self.root / "config" / "corpus.toml"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Self:
        """Build settings from `env` (default: the real environment) and `<root>/.env`."""
        environ = os.environ if env is None else env
        raw_root = environ.get(_env_name("root"), "").strip()
        root = Path(raw_root).absolute() if raw_root else Path.cwd()
        values = {**_read_dotenv(root / ".env"), **environ}

        defaults = cls(root=root)
        overrides: dict[str, Any] = {}
        for field in fields(cls):
            if field.name == "root":
                continue
            name = _env_name(field.name)
            raw = values.get(name, "").strip()
            if not raw:
                continue
            convert = type(getattr(defaults, field.name))  # str, int or float
            try:
                overrides[field.name] = convert(raw)
            except ValueError:
                kind = "a whole number" if convert is int else "a number"
                raise ValueError(f"{name} must be {kind}, got {raw!r}") from None
        return cls(root=root, **overrides)


def _read_dotenv(path: Path) -> dict[str, str]:
    """Read `KEY=VALUE` lines. Blank lines and `#` comments are skipped; one pair of matching
    quotes around a value is removed. A missing file is not an error."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    pairs: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        pairs[key.strip()] = value
    return pairs
