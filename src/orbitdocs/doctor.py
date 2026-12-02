"""`orbitdocs doctor`: is everything the program needs in place, and if not, what to do.

Each check stands alone, so one missing thing does not hide the others. A check that fails
carries the fix in plain words. The checks only look: nothing is built, downloaded or changed,
and a missing index folder is not created.
"""

from dataclasses import dataclass

from orbitdocs.corpus import ManifestError, load_manifest
from orbitdocs.embed import make_embedder
from orbitdocs.generate.llm import LLMClient, LLMUnavailable, ModelNotPulled
from orbitdocs.settings import Settings
from orbitdocs.store import IndexLockedError, IndexMismatchError, VectorStore

PDFS = "PDFs in data/raw"
INDEX = "search index"
SERVER = "model server"
MODEL = "model available"


@dataclass(frozen=True)
class Check:
    """One thing checked. `detail` says what was found; `fix` is empty when `ok`."""

    name: str
    ok: bool
    fix: str
    detail: str = ""


def run_checks(settings: Settings, llm: LLMClient | None) -> list[Check]:
    """All checks, in the order a first-time setup needs them. Without a model client (`llm` is
    None) the two model checks are left out."""
    checks = [_check_pdfs(settings), _check_index(settings)]
    if llm is not None:
        checks.extend(_check_model(settings, llm))
    return checks


def _check_pdfs(settings: Settings) -> Check:
    try:
        specs = load_manifest(settings.corpus_path)
    except ManifestError as error:
        return Check(PDFS, False, f"Fix config/corpus.toml: {error}")
    missing = [spec.file for spec in specs if not (settings.raw_dir / spec.file).is_file()]
    found = f"{len(specs) - len(missing)} of {len(specs)} found"
    if missing:
        return Check(
            PDFS,
            False,
            f"Copy {', '.join(missing)} into data/raw (config/corpus.toml lists the file names).",
            found,
        )
    return Check(PDFS, True, "", found)


def _check_index(settings: Settings) -> Check:
    try:
        embedder = make_embedder(settings)
    except ValueError as error:
        return Check(INDEX, False, str(error))
    if not settings.index_dir.exists():  # opening it would create an empty one
        return Check(INDEX, False, "There is no index yet. Run `orbitdocs build` to create it.")
    try:
        store = VectorStore(settings.index_dir)
    except IndexLockedError as error:
        return Check(INDEX, False, str(error))
    try:
        meta = store.read_meta()
        detail = f"{meta.count} chunks, built with {meta.embedder}" if meta else ""
        try:
            store.assert_compatible(embedder.name)
        except IndexMismatchError as error:
            return Check(INDEX, False, str(error), detail)
        return Check(INDEX, True, "", detail)
    finally:
        store.close()


def _check_model(settings: Settings, llm: LLMClient) -> list[Check]:
    """One short question tells whether the server answers and whether the model is there."""
    pull = f"ollama pull {settings.llm_model}"
    try:
        llm.complete([{"role": "user", "content": "Reply with the single word: ok"}])
    except ModelNotPulled:
        return [
            Check(SERVER, True, "", "answers"),
            Check(MODEL, False, f"Run `{pull}`.", settings.llm_model),
        ]
    except LLMUnavailable as error:
        fix = (
            "Start Ollama (open the Ollama app, or run `ollama serve`). If the model is not "
            f"downloaded yet, run `{pull}`."
        )
        return [
            Check(SERVER, False, fix, str(error)),
            Check(MODEL, False, "", "not checked: the model server did not answer"),
        ]
    return [Check(SERVER, True, "", "answers"), Check(MODEL, True, "", settings.llm_model)]
