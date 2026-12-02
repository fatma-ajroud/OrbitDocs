"""The real local model: a plumbing check that Ollama answers in the shape the program reads.

Not a benchmark and not a quality test: it asks whether the server is up, whether the model returns
a reply that `generate_reply` can read, and whether the prompt-size estimate in `generate.prompt`
is not too optimistic for this model's tokenizer. It needs Ollama running with the model pulled
(`ollama pull gemma3:4b`), and a CPU answer takes about a minute, so it runs only when asked:

    ORBITDOCS_RUN_MODEL_TESTS=1 pytest tests/test_ollama_real.py -q -s

The model and server come from the same ORBITDOCS_* settings the program uses.
"""

import os

import pytest

from orbitdocs.generate.llm import OpenAICompatClient, Reply, generate_reply
from orbitdocs.generate.prompt import CHARS_PER_TOKEN, build_messages, fit_hits
from orbitdocs.settings import Settings
from orbitdocs.types import Chunk, DocumentSpec, Hit

pytestmark = pytest.mark.skipif(
    os.environ.get("ORBITDOCS_RUN_MODEL_TESTS") != "1",
    reason="needs a running Ollama with the model pulled; set ORBITDOCS_RUN_MODEL_TESTS=1 to run",
)

DOCS = {
    "cds": DocumentSpec(
        id="cds",
        title="CubeSat Design Specification Rev 14.1",
        short_title="CDS Rev 14.1",
        file="a",
    ),
}
QUESTION = "What is the maximum mass of a 1U CubeSat?"


def _hit(page: int, text: str) -> Hit:
    return Hit(Chunk(f"cds-{page}", "cds", page, "Mass limits", "text", "en", text), 0.9)


@pytest.fixture(scope="module")
def client() -> OpenAICompatClient:
    settings = Settings.from_env()
    return OpenAICompatClient(
        settings.llm_base_url,
        settings.llm_api_key,
        settings.llm_model,
        timeout=300.0,  # the first call loads the model, which takes a while on a CPU
    )


def test_the_model_returns_a_reply_the_program_can_read(client: OpenAICompatClient) -> None:
    messages = build_messages(
        QUESTION, [_hit(12, "Mass: 1U up to 2 kg, 2U up to 4 kg, 3U up to 6 kg.")], DOCS
    )
    reply = generate_reply(client, messages)
    assert isinstance(reply, Reply)
    assert reply.abstain or reply.answer
    assert client.last_usage is not None and client.last_usage.prompt_tokens > 0


def test_a_prompt_cut_to_the_budget_is_not_longer_than_the_estimate_says(
    client: OpenAICompatClient,
) -> None:
    # Technical English with many numbers and units is close to the worst case for a tokenizer.
    hits = [
        _hit(
            page, f"Section {page}.1: the rail width shall be {page}.5 mm and the mass {page} kg. "
        )
        for page in range(1, 60)
    ]
    settings = Settings.from_env()
    kept = fit_hits(QUESTION, hits, DOCS, settings.llm_context_tokens)
    messages = build_messages(QUESTION, kept, DOCS)
    generate_reply(client, messages)
    assert client.last_usage is not None
    characters = sum(len(message["content"]) for message in messages)
    measured = characters / client.last_usage.prompt_tokens
    print(f"\nmeasured {measured:.2f} characters per token (the estimate uses {CHARS_PER_TOKEN})")
    assert measured >= CHARS_PER_TOKEN, (
        f"the estimate assumes {CHARS_PER_TOKEN} characters per token but this model gave "
        f"{measured:.2f}: lower CHARS_PER_TOKEN so the prompt cannot overflow the context"
    )
