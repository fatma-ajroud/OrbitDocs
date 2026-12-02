"""The vector store: indexing, searching, filtering, and refusing a mismatched index."""

from pathlib import Path

import pytest

from orbitdocs.embed import HashingEmbedder, embedding_text
from orbitdocs.store import (
    IndexLockedError,
    IndexMeta,
    IndexMismatchError,
    VectorStore,
    fingerprint,
)
from orbitdocs.types import Chunk

EMBEDDER = HashingEmbedder()


def chunk(id: str, doc_id: str, text: str, heading: str = "") -> Chunk:
    return Chunk(
        id=id, doc_id=doc_id, page=3, heading=heading, kind="text", language="en", text=text
    )


CHUNKS = [
    chunk("a", "cds", "The maximum mass of a 1U CubeSat is 2 kg.", "2.2 Mass"),
    chunk("b", "cds", "Rails shall be hard anodized aluminum.", "2.2 Rails"),
    chunk("c", "lsp", "Radio licensing is the responsibility of the developer."),
]


def meta_for(chunks: list[Chunk], embedder: str = EMBEDDER.name) -> IndexMeta:
    return IndexMeta(embedder, EMBEDDER.dim, fingerprint(chunks), len(chunks))


def indexed(store: VectorStore, chunks: list[Chunk] = CHUNKS) -> VectorStore:
    vectors = EMBEDDER.embed([embedding_text(c) for c in chunks])
    store.recreate(EMBEDDER.dim)
    store.index(chunks, vectors, meta_for(chunks))
    return store


def query(text: str) -> list[float]:
    return EMBEDDER.embed([text])[0]


def test_the_chunk_sharing_most_words_with_the_question_ranks_first() -> None:
    store = indexed(VectorStore(None))
    hits = store.search(query("maximum mass of a 1U CubeSat"), k=3)
    assert [h.chunk.id for h in hits][0] == "a"
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_search_returns_at_most_k_hits() -> None:
    store = indexed(VectorStore(None))
    assert len(store.search(query("CubeSat"), k=2)) == 2


def test_a_document_filter_leaves_out_the_other_documents() -> None:
    store = indexed(VectorStore(None))
    hits = store.search(query("maximum mass of a 1U CubeSat"), k=3, doc_ids=["lsp"])
    assert [h.chunk.id for h in hits] == ["c"]


def test_an_empty_document_filter_matches_nothing() -> None:
    store = indexed(VectorStore(None))
    assert store.search(query("CubeSat"), k=3, doc_ids=[]) == []


def test_indexing_the_same_chunks_twice_keeps_three_points() -> None:
    store = indexed(VectorStore(None))
    vectors = EMBEDDER.embed([embedding_text(c) for c in CHUNKS])
    store.index(CHUNKS, vectors, meta_for(CHUNKS))
    assert store.count() == 3


def test_a_stored_chunk_comes_back_unchanged() -> None:
    store = indexed(VectorStore(None))
    assert store.get_chunk("a") == CHUNKS[0]
    assert store.get_chunk("missing") is None


def test_search_hits_carry_the_whole_chunk() -> None:
    store = indexed(VectorStore(None))
    (hit,) = store.search(query("hard anodized rails"), k=1)
    assert hit.chunk == CHUNKS[1]


def test_searching_an_empty_store_gives_no_hits() -> None:
    store = VectorStore(None)
    assert store.search(query("anything"), k=5) == []
    assert store.count() == 0
    assert store.read_meta() is None


def test_recreate_drops_what_was_indexed() -> None:
    store = indexed(VectorStore(None))
    store.recreate(EMBEDDER.dim)
    assert store.count() == 0
    assert store.read_meta() is None


def test_metadata_is_stored_with_the_index() -> None:
    store = indexed(VectorStore(None))
    assert store.read_meta() == meta_for(CHUNKS)


def test_vectors_and_chunks_must_pair_up() -> None:
    store = VectorStore(None)
    store.recreate(EMBEDDER.dim)
    with pytest.raises(ValueError, match="3 chunks but 1 vectors"):
        store.index(CHUNKS, EMBEDDER.embed(["one"]), meta_for(CHUNKS))


def test_fingerprint_changes_when_a_text_changes_but_not_when_the_order_does() -> None:
    changed = [
        chunk("a", "cds", "The maximum mass of a 1U CubeSat is 3 kg.", "2.2 Mass"),
        *CHUNKS[1:],
    ]
    assert fingerprint(CHUNKS) != fingerprint(changed)
    assert fingerprint(CHUNKS) == fingerprint(list(reversed(CHUNKS)))


def test_fingerprint_changes_when_a_heading_or_page_changes() -> None:
    other_heading = [chunk("a", "cds", CHUNKS[0].text, "2.3 Other"), *CHUNKS[1:]]
    assert fingerprint(CHUNKS) != fingerprint(other_heading)


def test_an_index_built_by_another_model_is_refused_with_the_fix() -> None:
    store = VectorStore(None)
    store.recreate(EMBEDDER.dim)
    store.index(
        CHUNKS, EMBEDDER.embed([embedding_text(c) for c in CHUNKS]), meta_for(CHUNKS, "model-a")
    )
    store.assert_compatible("model-a")  # the same model: fine
    with pytest.raises(IndexMismatchError, match="orbitdocs build"):
        store.assert_compatible("model-b")


def test_a_store_with_no_metadata_is_refused_with_the_fix() -> None:
    with pytest.raises(IndexMismatchError, match="orbitdocs build"):
        VectorStore(None).assert_compatible("model-a")


def test_a_folder_store_keeps_its_points_after_closing(tmp_path: Path) -> None:
    store = indexed(VectorStore(tmp_path / "index"))
    store.close()
    reopened = VectorStore(tmp_path / "index")
    assert reopened.count() == 3
    assert reopened.read_meta() == meta_for(CHUNKS)
    assert [h.chunk.id for h in reopened.search(query("hard anodized rails"), k=1)] == ["b"]
    reopened.close()


def test_a_folder_in_use_by_another_process_is_reported_clearly(tmp_path: Path) -> None:
    first = VectorStore(tmp_path / "index")
    with pytest.raises(IndexLockedError, match="another"):
        VectorStore(tmp_path / "index")
    first.close()


def test_recreate_on_a_folder_store_leaves_nothing_behind(tmp_path: Path) -> None:
    store = indexed(VectorStore(tmp_path / "index"))
    store.recreate(EMBEDDER.dim)
    assert store.count() == 0
    assert store.read_meta() is None
    store.close()
    reopened = VectorStore(tmp_path / "index")  # nothing comes back after a reopen either
    assert reopened.count() == 0
    reopened.close()


def test_recreate_refuses_to_clear_a_folder_that_holds_other_files(tmp_path: Path) -> None:
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "keep.txt").write_text("not an index", encoding="utf-8")
    store = VectorStore(folder)
    with pytest.raises(IndexLockedError, match="not part of an index"):
        store.recreate(EMBEDDER.dim)
    store.close()
    assert (folder / "keep.txt").read_text(encoding="utf-8") == "not an index"
