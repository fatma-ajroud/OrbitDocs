"""Embedding: the offline stand-in, the text that gets embedded, and choosing an embedder."""

import math
import sys

import pytest

from orbitdocs.embed import BgeM3Embedder, HashingEmbedder, embedding_text, make_embedder
from orbitdocs.settings import Settings
from orbitdocs.types import Chunk


def a_chunk(
    text: str = "The rails must be hard anodized.", heading: str = "2.2 Mechanical"
) -> Chunk:
    return Chunk(
        id="c1", doc_id="cds", page=11, heading=heading, kind="text", language="en", text=text
    )


def norm(vector: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vector))


def test_hashing_embedder_names_itself_after_its_size() -> None:
    embedder = HashingEmbedder()
    assert (embedder.name, embedder.dim) == ("hashing-256", 256)
    assert HashingEmbedder(dim=64).name == "hashing-64"


def test_hashing_vectors_have_the_declared_size_and_unit_length() -> None:
    vectors = HashingEmbedder().embed(["rail roughness", "mass of a 1U CubeSat", "!!!", ""])
    assert len(vectors) == 4
    for vector in vectors:
        assert len(vector) == 256
        assert norm(vector) == pytest.approx(1.0)


def test_the_same_text_gives_the_same_vector_and_different_text_does_not() -> None:
    embedder = HashingEmbedder()
    first, again, other = embedder.embed(["rail roughness", "rail roughness", "battery safety"])
    assert first == again
    assert first != other


def test_texts_sharing_words_are_closer_than_texts_sharing_none() -> None:
    embedder = HashingEmbedder()
    query, near, far = embedder.embed(
        ["maximum mass of a 1U CubeSat", "the 1U CubeSat mass limit is 2 kg", "licensing of radio"]
    )

    def cosine(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    assert cosine(query, near) > cosine(query, far)


def test_embedding_nothing_gives_nothing() -> None:
    assert HashingEmbedder().embed([]) == []


def test_the_embedded_text_starts_with_the_heading() -> None:
    chunk = a_chunk()
    assert embedding_text(chunk) == "2.2 Mechanical\nThe rails must be hard anodized."
    assert chunk.text == "The rails must be hard anodized."


def test_a_chunk_without_a_heading_is_embedded_as_its_text() -> None:
    assert embedding_text(a_chunk(heading="")) == "The rails must be hard anodized."


def test_make_embedder_picks_by_name() -> None:
    assert isinstance(
        make_embedder(Settings(root=Settings.from_env().root, embedder="hashing-256")),
        HashingEmbedder,
    )
    assert (
        make_embedder(Settings(root=Settings.from_env().root, embedder="bge-m3")).name == "bge-m3"
    )


def test_make_embedder_names_the_choices_when_it_does_not_know_one() -> None:
    settings = Settings(root=Settings.from_env().root, embedder="nope")
    with pytest.raises(ValueError, match=r"nope.*bge-m3"):
        make_embedder(settings)


def test_the_bge_m3_model_is_not_loaded_until_it_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # importing it now fails
    embedder = BgeM3Embedder()  # so this must not import it
    assert (embedder.name, embedder.dim) == ("bge-m3", 1024)
    with pytest.raises(RuntimeError, match="sentence-transformers"):
        embedder.embed(["anything"])


def test_embedding_nothing_with_bge_m3_does_not_load_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    assert BgeM3Embedder().embed([]) == []
