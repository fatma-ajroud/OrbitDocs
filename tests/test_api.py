"""The web API, driven through FastAPI's test client over a small synthetic project.

The project has two documents drawn by `make_pdf` (one with a table page), a third listed in the
manifest whose PDF is missing, a real index in memory, and a scripted model.
"""

import json
import os
import threading
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from conftest import MASS, PAGE_HEIGHT, RADIO, MakePdf, PageSpec, make_project
from fakes import FakeLLM
from orbitdocs.api import create_app
from orbitdocs.corpus import load_manifest
from orbitdocs.embed import HashingEmbedder, embedding_text
from orbitdocs.generate.llm import LLMUnavailable
from orbitdocs.ingest import ingest_corpus
from orbitdocs.pipeline import RAGService, Retrieving
from orbitdocs.retrieve import LexicalReranker, RetrievalResult, Retriever
from orbitdocs.settings import Settings
from orbitdocs.store import IndexMeta, IndexMismatchError, VectorStore, fingerprint
from orbitdocs.types import Chunk

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
QUESTION = "What is the maximum mass of a 1U CubeSat?"
TABLE = [["Class", "Mass"], ["1U", "2 kg"], ["3U", "4 kg"]]


def reply(answer: str, abstain: bool = False) -> str:
    return json.dumps({"abstain": abstain, "answer": answer})


@dataclass
class Api:
    client: TestClient
    settings: Settings
    llm: FakeLLM
    service: RAGService
    retriever: Retrieving
    chunks: list[Chunk]

    def chunk(self, doc_id: str, page: int) -> Chunk:
        return next(c for c in self.chunks if (c.doc_id, c.page) == (doc_id, page))


def build_api(
    root: Path,
    make_pdf: MakePdf,
    replies: list[str | Exception] | None = None,
    wrap: Callable[[Retriever], Retrieving] | None = None,
    evidence_floor: float = 0.0,
) -> Api:
    settings = make_project(
        root,
        make_pdf,
        {
            "alpha": [PageSpec(paragraphs=[MASS]), PageSpec(heading="2.2 Mass", table=TABLE)],
            "beta": [PageSpec(paragraphs=[RADIO])],
            "ghost": None,  # in the manifest, but its PDF is not on disk
        },
    )
    chunks, _ = ingest_corpus(settings, only=["alpha", "beta"])
    embedder = HashingEmbedder()
    store = VectorStore(None)
    store.recreate(embedder.dim)
    vectors = embedder.embed([embedding_text(c) for c in chunks])
    store.index(chunks, vectors, IndexMeta(embedder.name, embedder.dim, fingerprint(chunks), 3))
    retriever = Retriever(embedder, store, LexicalReranker(), search_k=6, context_k=3)
    searching: Retrieving = wrap(retriever) if wrap else retriever
    llm = FakeLLM(replies or [])
    documents = {spec.id: spec for spec in load_manifest(settings.corpus_path)}
    service = RAGService(searching, llm, documents, evidence_floor=evidence_floor)
    client = TestClient(create_app(service, settings))
    return Api(client, settings, llm, service, searching, chunks)


@pytest.fixture
def api(tmp_path: Path, make_pdf: MakePdf) -> Api:
    return build_api(tmp_path, make_pdf)


# --- documents and pages ------------------------------------------------------------------------


def test_health_says_the_server_is_up(api: Api) -> None:
    response = api.client.get("/api/health")
    assert response.status_code == 200 and response.json() == {"status": "ok"}


def test_the_documents_are_listed_with_titles_and_page_counts(api: Api) -> None:
    response = api.client.get("/api/documents")
    assert response.status_code == 200
    documents = {d["id"]: d for d in response.json()["documents"]}
    assert list(documents) == ["alpha", "beta", "ghost"]  # the order of the manifest
    assert documents["alpha"] == {
        "id": "alpha",
        "title": "Doc alpha",
        "short_title": "alpha",
        "language": "en",
        "pages": 2,
    }
    assert documents["beta"]["pages"] == 1
    assert documents["ghost"]["pages"] == 0  # listed, but nothing to view


def test_a_page_comes_as_a_png_and_is_kept_for_next_time(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    import orbitdocs.api as module

    drawn: list[int] = []
    real = module.render_page_png

    def counting(path: Path, page: int, scale: float = 1.6) -> bytes:
        drawn.append(page)
        return real(path, page, scale)

    monkeypatch.setattr(module, "render_page_png", counting)
    first = api.client.get("/api/documents/alpha/pages/2.png")
    second = api.client.get("/api/documents/alpha/pages/2.png")
    assert first.status_code == 200 and first.headers["content-type"] == "image/png"
    assert first.content.startswith(PNG_SIGNATURE) and second.content == first.content
    assert drawn == [2]  # the second request was served from the cache
    cached = list((api.settings.cache_dir / "pages").rglob("*.png"))
    assert len(cached) == 1 and cached[0].read_bytes() == first.content


def test_a_changed_pdf_is_not_shown_from_an_old_picture(api: Api, make_pdf: MakePdf) -> None:
    before = api.client.get("/api/documents/beta/pages/1.png").content
    make_pdf(api.settings.raw_dir / "beta.pdf", [PageSpec(paragraphs=["Something else entirely."])])
    after = api.client.get("/api/documents/beta/pages/1.png").content
    assert after.startswith(PNG_SIGNATURE) and after != before


def test_a_cache_that_cannot_be_written_does_not_stop_the_page(api: Api) -> None:
    api.settings.cache_dir.mkdir(parents=True)
    (api.settings.cache_dir / "pages").write_text("a file where a folder should be")
    response = api.client.get("/api/documents/alpha/pages/1.png")
    assert response.status_code == 200 and response.content.startswith(PNG_SIGNATURE)


@pytest.mark.parametrize(
    "url",
    [
        "/api/documents/nope/pages/1.png",  # not in the manifest
        "/api/documents/ghost/pages/1.png",  # in the manifest, but the PDF is missing
        "/api/documents/alpha/pages/0.png",
        "/api/documents/alpha/pages/3.png",  # one past the last page
        "/api/documents/alpha/pages/99999.png",
        "/api/documents/alpha/pages/-1.png",
        "/api/documents/alpha/pages/01.png",  # one page, one address
        "/api/documents/alpha/pages/1.5.png",
        "/api/documents/alpha/pages/abc.png",
        "/api/documents/alpha/pages/1.jpg",
        "/api/documents/alpha/pages/1.pn",
        "/api/documents/alpha/pages/1.pngx",
        "/api/documents/alpha/pages/1.png.exe",
        "/api/documents/alpha/pages/1",
        "/api/documents/..%2F..%2Fsecret/pages/1.png",
        "/api/documents/%2e%2e/pages/1.png",
        "/api/documents/alpha.pdf/pages/1.png",
        "/api/documents/alpha%00/pages/1.png",
    ],
)
def test_a_page_that_does_not_exist_is_not_found_and_no_path_is_revealed(
    api: Api, tmp_path: Path, url: str
) -> None:
    response = api.client.get(url)
    assert response.status_code == 404
    assert str(tmp_path) not in response.text and ".pdf" not in response.text


def test_each_page_picture_is_kept_under_the_name_of_the_pdf_it_came_from(api: Api) -> None:
    for page in (1, 2):
        assert api.client.get(f"/api/documents/alpha/pages/{page}.png").status_code == 200
    stat = (api.settings.raw_dir / "alpha.pdf").stat()
    folder = api.settings.cache_dir / "pages" / "alpha"
    assert sorted(path.name for path in folder.iterdir()) == [
        f"1-{stat.st_size}-{stat.st_mtime_ns}.png",
        f"2-{stat.st_size}-{stat.st_mtime_ns}.png",
    ]


def test_a_pdf_replaced_by_another_of_the_same_age_is_not_shown_from_an_old_picture(
    api: Api, make_pdf: MakePdf
) -> None:
    path = api.settings.raw_dir / "beta.pdf"
    before = api.client.get("/api/documents/beta/pages/1.png").content
    stamp = path.stat().st_mtime_ns
    make_pdf(path, [PageSpec(paragraphs=["A different and rather longer text. " * 6])])
    os.utime(path, ns=(stamp, stamp))  # the same time, another size
    after = api.client.get("/api/documents/beta/pages/1.png").content
    assert after.startswith(PNG_SIGNATURE) and after != before


def test_pictures_of_a_page_that_cannot_be_read_are_not_found_whatever_the_reason(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    import orbitdocs.api as module

    def unreadable(*args: object, **kwargs: object) -> object:
        raise OSError("the disk went away")

    monkeypatch.setattr(module, "render_page_png", unreadable)
    monkeypatch.setattr(module, "locate_passage", unreadable)
    assert api.client.get("/api/documents/alpha/pages/1.png").status_code == 404
    highlight = api.client.get(f"/api/passages/{api.chunk('alpha', 1).id}/highlight")
    assert highlight.status_code == 404


def test_a_document_whose_pages_cannot_be_counted_is_listed_with_no_pages(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    import orbitdocs.api as module

    def unreadable(*args: object, **kwargs: object) -> object:
        raise OSError("the disk went away")

    monkeypatch.setattr(module, "page_count", unreadable)
    documents = api.client.get("/api/documents").json()["documents"]
    assert [d["pages"] for d in documents] == [0, 0, 0]


def test_a_picture_that_cannot_be_saved_leaves_no_half_written_file(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    import orbitdocs.api as module

    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError("cannot replace")

    monkeypatch.setattr(module.os, "replace", refuse)
    response = api.client.get("/api/documents/alpha/pages/1.png")
    assert response.status_code == 200 and response.content.startswith(PNG_SIGNATURE)
    assert list((api.settings.cache_dir / "pages").rglob("*")) == [
        api.settings.cache_dir / "pages" / "alpha"
    ]


def test_pdfs_are_opened_by_one_request_at_a_time(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    import orbitdocs.api as module

    guard = threading.Lock()
    state = {"active": 0, "peak": 0}

    def watched(real: Callable[..., Any]) -> Callable[..., Any]:
        def inner(*args: Any, **kwargs: Any) -> Any:
            with guard:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            try:
                time.sleep(0.05)  # long enough for another request to arrive
                return real(*args, **kwargs)
            finally:
                with guard:
                    state["active"] -= 1

        return inner

    monkeypatch.setattr(module, "render_page_png", watched(module.render_page_png))
    monkeypatch.setattr(module, "page_count", watched(module.page_count))
    urls = [
        "/api/documents/alpha/pages/1.png",
        "/api/documents/alpha/pages/2.png",
        "/api/documents/beta/pages/1.png",
        "/api/documents",
        "/api/documents",
    ]
    codes: list[int] = []
    threads = [
        threading.Thread(target=lambda url=url: codes.append(api.client.get(url).status_code))
        for url in urls
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert codes == [200] * 5 and state["peak"] == 1


# --- highlights ---------------------------------------------------------------------------------


def test_a_passage_is_marked_on_its_page(api: Api) -> None:
    chunk = api.chunk("alpha", 1)
    response = api.client.get(f"/api/passages/{chunk.id}/highlight")
    assert response.status_code == 200
    body = response.json()
    assert (body["chunk_id"], body["doc_id"], body["page"]) == (chunk.id, "alpha", 1)
    assert len(body["boxes"]) == 2  # the paragraph runs to two lines
    for x0, y0, x1, y1 in body["boxes"]:
        assert 0 <= x0 < x1 <= 1 and 200 / PAGE_HEIGHT - 0.01 <= y0 < y1 <= 260 / PAGE_HEIGHT


def test_a_table_passage_is_marked_on_the_cells(api: Api) -> None:
    chunk = api.chunk("alpha", 2)
    assert chunk.kind == "table"
    boxes = api.client.get(f"/api/passages/{chunk.id}/highlight").json()["boxes"]
    assert boxes
    assert all(y0 >= 560 / PAGE_HEIGHT - 0.01 and y1 <= 1 for _, y0, _, y1 in boxes)


def test_a_passage_nobody_has_indexed_is_not_found(api: Api) -> None:
    response = api.client.get("/api/passages/no-such-passage/highlight")
    assert response.status_code == 404


def test_a_passage_whose_pdf_is_gone_is_not_found_and_no_path_is_revealed(
    api: Api, tmp_path: Path
) -> None:
    chunk = api.chunk("beta", 1)
    (api.settings.raw_dir / "beta.pdf").unlink()
    response = api.client.get(f"/api/passages/{chunk.id}/highlight")
    assert response.status_code == 404
    assert response.json() == {"detail": "the page of this passage is not available"}
    assert str(tmp_path) not in response.text


def test_a_passage_of_a_document_that_left_the_manifest_is_not_found(api: Api) -> None:
    chunk = api.chunk("beta", 1)
    del api.service.documents["beta"]  # the manifest was edited after the index was built
    response = api.client.get(f"/api/passages/{chunk.id}/highlight")
    assert response.status_code == 404 and response.json() == {"detail": "no such passage"}


# --- ask and search -----------------------------------------------------------------------------


def test_a_question_gets_an_answer_with_its_sources(tmp_path: Path, make_pdf: MakePdf) -> None:
    api = build_api(tmp_path, make_pdf, [reply("The maximum mass is 2 kg [C1].")])
    response = api.client.post("/api/ask", json={"question": QUESTION})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "The maximum mass is 2 kg [C1]."
    assert (body["abstained"], body["search_only"]) == (False, False)
    assert body["warnings"] == []
    top = body["hits"][0]
    assert top["doc_id"] == "alpha" and top["page"] == 1 and 0 <= top["score"] <= 1
    assert [c["marker"] for c in body["citations"]] == ["C1"]
    cited = body["citations"][0]
    assert cited["chunk_id"] == top["chunk_id"]
    assert cited["doc_title"] == "alpha" and cited["page"] == 1
    assert cited["text"] == api.chunk("alpha", 1).text
    assert set(body["timings"]) == {"embed", "search", "rerank", "model"}


def test_each_passage_carries_its_document_title_and_its_own_fields(api: Api) -> None:
    alpha = api.service.documents["alpha"]
    api.service.documents["alpha"] = replace(alpha, short_title="Alpha Guide")
    hits = api.client.post("/api/search", json={"question": QUESTION}).json()["hits"]
    assert {hit["kind"] for hit in hits} >= {"table", "text"}
    for hit in hits:
        chunk = api.service.get_chunk(hit["chunk_id"])
        assert chunk is not None
        assert (hit["doc_id"], hit["page"], hit["heading"], hit["kind"], hit["text"]) == (
            chunk.doc_id,
            chunk.page,
            chunk.heading,
            chunk.kind,
            chunk.text,
        )
        assert hit["doc_title"] == {"alpha": "Alpha Guide", "beta": "beta"}[chunk.doc_id]
    assert any(hit["heading"] for hit in hits)


def test_a_passage_of_a_document_that_left_the_manifest_is_titled_by_its_id(api: Api) -> None:
    del api.service.documents["beta"]
    hits = api.client.post("/api/search", json={"question": "licensing"}).json()["hits"]
    assert {hit["doc_id"]: hit["doc_title"] for hit in hits}["beta"] == "beta"


def test_scores_are_rounded_to_four_places_and_timings_to_thousandths(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    api = build_api(tmp_path, make_pdf, [LLMUnavailable("down")])
    found = api.service.search(QUESTION, None)
    scores = [
        hit["score"]
        for hit in api.client.post("/api/search", json={"question": QUESTION}).json()["hits"]
    ]
    assert scores == [round(hit.score, 4) for hit in found]
    assert any(round(hit.score, 4) != round(hit.score, 1) for hit in found)  # the test can tell

    real = api.service.ask(QUESTION, None)
    api.service.ask = lambda *args, **kwargs: replace(real, timings={"model": 1.23456})  # type: ignore[method-assign]
    body = api.client.post("/api/ask", json={"question": QUESTION}).json()
    assert body["timings"] == {"model": 1.235}


def test_the_answer_lists_what_the_checks_found(tmp_path: Path, make_pdf: MakePdf) -> None:
    api = build_api(tmp_path, make_pdf, [reply("The maximum mass is 7 kg [C1].")])
    body = api.client.post("/api/ask", json={"question": QUESTION}).json()
    assert body["warnings"] == ["number_not_in_sources:7"]


def test_without_enough_evidence_the_answer_is_a_refusal_with_the_closest_passages(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    api = build_api(tmp_path, make_pdf, ["Not in the documents."], evidence_floor=1.1)
    body = api.client.post("/api/ask", json={"question": QUESTION}).json()
    assert body["abstained"] is True and body["answer"] == "Not in the documents."
    assert body["citations"] == [] and body["hits"]


def test_a_model_that_refuses_is_reported_as_abstained(tmp_path: Path, make_pdf: MakePdf) -> None:
    api = build_api(tmp_path, make_pdf, [reply("The passages do not say.", abstain=True)])
    body = api.client.post("/api/ask", json={"question": QUESTION}).json()
    assert body["abstained"] is True and body["search_only"] is False
    assert body["answer"] == "The passages do not say."


def test_with_the_model_down_the_passages_still_come_back(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    api = build_api(tmp_path, make_pdf, [LLMUnavailable("down")])
    response = api.client.post("/api/ask", json={"question": QUESTION})
    body = response.json()
    assert response.status_code == 200
    assert body["search_only"] is True and body["answer"] == "" and body["hits"]
    assert body["warnings"] == ["model_unavailable"]


def test_the_document_filter_reaches_the_search(tmp_path: Path, make_pdf: MakePdf) -> None:
    api = build_api(tmp_path, make_pdf, [reply("Licensing is up to the developer [C1].")] * 2)
    only = api.client.post("/api/ask", json={"question": "licensing", "doc_ids": ["beta"]}).json()
    assert {hit["doc_id"] for hit in only["hits"]} == {"beta"}
    every = api.client.post("/api/ask", json={"question": "licensing", "doc_ids": []}).json()
    assert {hit["doc_id"] for hit in every["hits"]} == {"alpha", "beta"}


def test_a_search_returns_the_passages_with_scores_and_never_asks_the_model(api: Api) -> None:
    response = api.client.post("/api/search", json={"question": QUESTION})
    assert response.status_code == 200
    hits = response.json()["hits"]
    assert hits and hits[0]["doc_id"] == "alpha" and "score" in hits[0]
    assert [hit["score"] for hit in hits] == sorted((hit["score"] for hit in hits), reverse=True)
    assert api.llm.calls == []
    only = api.client.post("/api/search", json={"question": QUESTION, "doc_ids": ["beta"]})
    assert {hit["doc_id"] for hit in only.json()["hits"]} == {"beta"}


BAD_BODIES: list[Any] = [
    {},  # no question
    {"question": ""},
    {"question": "   "},
    {"question": "x" * 2001},
    {"question": 5},
    {"question": QUESTION, "doc_ids": ["nope"]},
    {"question": QUESTION, "doc_ids": "alpha"},
    ["not", "an", "object"],
]


@pytest.mark.parametrize("path", ["/api/ask", "/api/search"])
@pytest.mark.parametrize("body", BAD_BODIES)
def test_a_bad_request_is_a_422_with_a_short_message_and_runs_nothing(
    api: Api, path: str, body: Any
) -> None:
    response = api.client.post(path, json=body)
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert isinstance(detail, str) and 0 < len(detail) < 300
    assert "xxxxxxxx" not in response.text  # the question is not echoed back
    assert api.llm.calls == []


def test_the_message_names_each_field_that_is_wrong(api: Api) -> None:
    detail = api.client.post("/api/ask", json={"doc_ids": "alpha"}).json()["detail"]
    problems = detail.split("; ")
    assert len(problems) == 2
    assert problems[0].startswith("question: ") and problems[1].startswith("doc_ids: ")
    assert "body" not in detail


def test_a_message_about_many_problems_is_cut_to_three_hundred_characters(api: Api) -> None:
    body = {"question": QUESTION, "doc_ids": [1] * 100}
    detail = api.client.post("/api/ask", json=body).json()["detail"]
    assert len(detail) == 300 and detail.startswith("doc_ids.0: ")


def test_a_body_that_is_not_json_is_a_422(api: Api) -> None:
    response = api.client.post(
        "/api/ask", content=b"just words", headers={"content-type": "text/plain"}
    )
    assert response.status_code == 422 and isinstance(response.json()["detail"], str)


def test_the_longest_allowed_question_is_accepted(tmp_path: Path, make_pdf: MakePdf) -> None:
    api = build_api(tmp_path, make_pdf, [reply("Up to 2 kg [C1].")])
    assert api.client.post("/api/ask", json={"question": "x" * 2000}).status_code == 200


def test_a_question_limit_set_in_the_settings_is_the_one_that_applies(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    api = build_api(tmp_path, make_pdf)
    api.service.max_question_chars = 10
    response = api.client.post("/api/ask", json={"question": "x" * 11})
    assert response.status_code == 422 and "10" in response.json()["detail"]


@pytest.mark.parametrize(
    "error",
    [RuntimeError("the embedding library is not installed"), IndexMismatchError("no index")],
)
def test_a_service_that_cannot_work_is_a_503_that_says_why(
    api: Api, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def broken(*args: object, **kwargs: object) -> object:
        raise error

    monkeypatch.setattr(api.service, "ask", broken)
    monkeypatch.setattr(api.service, "search", broken)
    monkeypatch.setattr(api.service, "get_chunk", broken)
    for response in (
        api.client.post("/api/ask", json={"question": QUESTION}),
        api.client.post("/api/search", json={"question": QUESTION}),
        api.client.get("/api/passages/x/highlight"),
    ):
        assert response.status_code == 503
        assert response.json() == {"detail": str(error)}


# --- one thing at a time -------------------------------------------------------------------------


class Watching:
    """Wraps a retriever: counts how many calls run at once, and can hold a search until told."""

    def __init__(self, inner: Retriever) -> None:
        self.inner = inner
        self.active = 0
        self.peak = 0
        self.started = threading.Event()
        self.release: threading.Event | None = None
        self._guard = threading.Lock()

    def _run(self, work: Callable[[], Any]) -> Any:
        with self._guard:
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            self.started.set()
            if self.release is not None:
                assert self.release.wait(10), "the test never released the search"
            else:
                time.sleep(0.05)  # long enough for another request to arrive
            return work()
        finally:
            with self._guard:
                self.active -= 1

    def retrieve_detailed(
        self, question: str, doc_ids: Collection[str] | None = None
    ) -> RetrievalResult:
        return self._run(lambda: self.inner.retrieve_detailed(question, doc_ids))  # type: ignore[no-any-return]

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        return self._run(lambda: self.inner.get_chunk(chunk_id))  # type: ignore[no-any-return]


def test_the_models_and_the_index_are_used_by_one_request_at_a_time(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    replies: list[str | Exception] = [reply("Up to 2 kg [C1].")] * 2
    api = build_api(tmp_path, make_pdf, replies, wrap=Watching)
    chunk = api.chunk("alpha", 1)
    jobs = [
        lambda: api.client.post("/api/ask", json={"question": QUESTION}),
        lambda: api.client.post("/api/ask", json={"question": QUESTION}),
        lambda: api.client.post("/api/search", json={"question": QUESTION}),
        lambda: api.client.post("/api/search", json={"question": QUESTION}),
        lambda: api.client.get(f"/api/passages/{chunk.id}/highlight"),
        lambda: api.client.get(f"/api/passages/{chunk.id}/highlight"),
    ]
    codes: list[int] = []
    threads = [
        threading.Thread(target=lambda job=job: codes.append(job().status_code)) for job in jobs
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    watcher = api.retriever
    assert isinstance(watcher, Watching)
    assert codes == [200] * 6
    assert watcher.peak == 1


def test_a_page_can_be_viewed_while_a_question_is_being_answered(
    tmp_path: Path, make_pdf: MakePdf
) -> None:
    api = build_api(tmp_path, make_pdf, [reply("Up to 2 kg [C1].")], wrap=Watching)
    watcher = api.retriever
    assert isinstance(watcher, Watching)
    watcher.release = threading.Event()
    answers: list[int] = []
    pages: list[int] = []
    asker = threading.Thread(
        target=lambda: answers.append(
            api.client.post("/api/ask", json={"question": QUESTION}).status_code
        )
    )
    asker.start()
    assert watcher.started.wait(10)  # the question is now being worked on
    viewer = threading.Thread(
        target=lambda: pages.append(api.client.get("/api/documents/alpha/pages/1.png").status_code)
    )
    viewer.start()
    viewer.join(10)
    viewed_in_time = not viewer.is_alive()
    watcher.release.set()
    asker.join(10)
    viewer.join(10)
    assert viewed_in_time and pages == [200] and answers == [200]


# --- the web site -------------------------------------------------------------------------------


def test_the_web_folder_is_served_at_the_root(tmp_path: Path, make_pdf: MakePdf) -> None:
    api = build_api(tmp_path, make_pdf)
    web = api.settings.web_dir
    (web / "css").mkdir(parents=True)
    (web / "index.html").write_text("<h1>OrbitDocs</h1>", encoding="utf-8")
    (web / "css" / "site.css").write_text("body {}", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("not for the web", encoding="utf-8")
    (tmp_path / ".env").write_text("ORBITDOCS_LLM_API_KEY=secret", encoding="utf-8")
    client = TestClient(create_app(api.service, api.settings))  # created after the folder exists
    assert client.get("/").text == "<h1>OrbitDocs</h1>"
    assert client.get("/css/site.css").text == "body {}"
    assert client.get("/api/health").json() == {"status": "ok"}  # the API wins over the site
    assert client.get("/api/nothing-here").status_code == 404
    for url in ("/secret.txt", "/../secret.txt", "/%2e%2e/secret.txt", "/.env", "/..%2F.env"):
        response = client.get(url)
        assert response.status_code == 404 and "secret" not in response.text


def test_without_a_web_folder_the_api_still_works(api: Api) -> None:
    assert api.client.get("/").status_code == 404
    assert api.client.get("/api/health").status_code == 200
