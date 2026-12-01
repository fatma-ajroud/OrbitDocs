"""The real BGE-M3 model: a plumbing check that a question in four languages finds its passage.

Not a benchmark: it asks whether the model loads, returns vectors of the declared size, and puts a
French, Spanish or German question nearest the English sentence that answers it. It downloads the
model (about 2 GB) the first time, so it runs only when asked:

    ORBITDOCS_RUN_MODEL_TESTS=1 pytest tests/test_models_real.py -q
"""

import math
import os

import pytest

from orbitdocs.embed import BgeM3Embedder

pytestmark = pytest.mark.skipif(
    os.environ.get("ORBITDOCS_RUN_MODEL_TESTS") != "1",
    reason="downloads and runs BGE-M3; set ORBITDOCS_RUN_MODEL_TESTS=1 to run",
)

PASSAGES = [
    "A 1U CubeSat shall not exceed 2.00 kg in mass.",
    "The rails shall have a surface roughness less than 1.6 micrometres.",
    "Radio frequency licensing is the responsibility of the developer.",
]
QUESTIONS = {
    "en": "What is the maximum mass of a 1U CubeSat?",
    "fr": "Quelle est la masse maximale d'un CubeSat 1U ?",
    "es": "¿Cuál es la masa máxima de un CubeSat 1U?",
    "de": "Was ist die maximale Masse eines 1U-CubeSats?",
}


@pytest.fixture(scope="module")
def embedder() -> BgeM3Embedder:
    return BgeM3Embedder()


def test_vectors_have_the_declared_size_and_unit_length(embedder: BgeM3Embedder) -> None:
    (vector,) = embedder.embed(PASSAGES[:1])
    assert len(vector) == embedder.dim
    assert math.sqrt(sum(x * x for x in vector)) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("language", QUESTIONS)
def test_a_question_is_nearest_the_passage_that_answers_it(
    embedder: BgeM3Embedder, language: str
) -> None:
    question, *passages = embedder.embed([QUESTIONS[language], *PASSAGES])
    scores = [sum(q * p for q, p in zip(question, passage, strict=True)) for passage in passages]
    assert scores.index(max(scores)) == 0, scores
