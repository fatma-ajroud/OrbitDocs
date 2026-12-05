"""The web API: the documents, their page pictures, where a passage sits on its page, and
questions. The web site (`web/`) is served from the same address, so the browser needs no
cross-origin permission.

Two rules keep it safe and simple:
* No file name or path ever comes from a request. A document is chosen by an id that must be in
  the manifest, a page by a number checked against the PDF, a passage by an id found in the index;
  a response never contains a file system path.
* The index and the models are used by one request at a time (a lock around every use of the
  `RAGService`): the local index and the models are not meant to be shared between threads, and
  on a CPU two questions at once would only make both slow. Page pictures use PDF files only and
  do not wait for a question to finish.
"""

import os
import re
import threading
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any, TypeVar

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from orbitdocs.highlight import PageOutOfRange, locate_passage, page_count, render_page_png
from orbitdocs.pipeline import RAGService
from orbitdocs.settings import Settings
from orbitdocs.store import IndexMismatchError
from orbitdocs.types import Chunk, Hit

T = TypeVar("T")

_PAGE_FILE = re.compile(r"([1-9][0-9]{0,6})\.png")  # "12.png": one address for one page
_PICTURE_ERRORS = (PageOutOfRange, RuntimeError, OSError)  # a page that cannot be drawn
_REQUEST_PARTS = {"body"}  # where the problem is found; the person only needs the field


class AskRequest(BaseModel):
    """A question, optionally limited to some documents. The longest question allowed is the
    `max_question_chars` setting, checked by the service."""

    question: str
    doc_ids: list[str] | None = None


def create_app(service: RAGService, settings: Settings) -> FastAPI:
    app = FastAPI(title="OrbitDocs")
    documents = service.documents
    service_lock = threading.Lock()  # the index and the models: one request at a time
    pdf_lock = threading.Lock()  # PyMuPDF is not safe to use from two threads at once

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        """One short sentence, never the input (it may be a long question)."""
        problems = []
        for problem in error.errors():
            where = ".".join(str(part) for part in problem["loc"] if part not in _REQUEST_PARTS)
            problems.append(f"{where}: {problem['msg']}" if where else str(problem["msg"]))
        return JSONResponse({"detail": "; ".join(problems)[:300]}, status_code=422)

    def use_service(work: Callable[[], T]) -> T:
        with service_lock:
            try:
                return work()
            except ValueError as error:  # an empty or too long question, an unknown document id
                raise HTTPException(422, str(error)) from error
            except (IndexMismatchError, RuntimeError) as error:  # no index, a library missing
                raise HTTPException(503, str(error)) from error

    def title_of(doc_id: str) -> str:
        spec = documents.get(doc_id)
        return spec.short_title if spec else doc_id

    def passage(chunk: Chunk) -> dict[str, Any]:
        return {
            "chunk_id": chunk.id,
            "doc_id": chunk.doc_id,
            "doc_title": title_of(chunk.doc_id),
            "page": chunk.page,
            "heading": chunk.heading,
            "kind": chunk.kind,
            "text": chunk.text,
        }

    def hit(found: Hit) -> dict[str, Any]:
        return {**passage(found.chunk), "score": round(found.score, 4)}

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/documents")
    def list_documents() -> dict[str, Any]:
        listed = []
        for spec in documents.values():
            try:
                with pdf_lock:
                    pages = page_count(settings.raw_dir / spec.file)
            except (RuntimeError, OSError):
                pages = 0  # the PDF is missing or unreadable: listed, but nothing to view
            listed.append(
                {
                    "id": spec.id,
                    "title": spec.title,
                    "short_title": spec.short_title,
                    "language": spec.language,
                    "pages": pages,
                }
            )
        return {"documents": listed}

    @app.get("/api/documents/{doc_id}/pages/{page_file}")
    def page_image(doc_id: str, page_file: str) -> Response:
        spec = documents.get(doc_id)
        found = _PAGE_FILE.fullmatch(page_file)
        if spec is None or found is None:
            raise HTTPException(404, "no such page")
        number = int(found[1])
        pdf = settings.raw_dir / spec.file
        try:
            stat = pdf.stat()
        except OSError as error:
            raise HTTPException(404, "no such page") from error
        # The PDF's size and time are part of the name, so a replaced PDF is never shown from an
        # old picture. `spec.id` passed the manifest's own check (letters, digits, - and _).
        cached = (
            settings.cache_dir
            / "pages"
            / spec.id
            / f"{number}-{stat.st_size}-{stat.st_mtime_ns}.png"
        )
        with pdf_lock:
            data = _read(cached)
            if data is None:
                try:
                    data = render_page_png(pdf, number)
                except _PICTURE_ERRORS as error:
                    raise HTTPException(404, "no such page") from error
                _remember(cached, data)
        return Response(data, media_type="image/png")

    @app.get("/api/passages/{chunk_id}/highlight")
    def highlight(chunk_id: str) -> dict[str, Any]:
        chunk = use_service(lambda: service.get_chunk(chunk_id))
        spec = documents.get(chunk.doc_id) if chunk else None
        if chunk is None or spec is None:
            raise HTTPException(404, "no such passage")
        try:
            with pdf_lock:
                boxes = locate_passage(settings.raw_dir / spec.file, chunk.page, chunk.text)
        except _PICTURE_ERRORS as error:
            raise HTTPException(404, "the page of this passage is not available") from error
        return {
            "chunk_id": chunk.id,
            "doc_id": chunk.doc_id,
            "page": chunk.page,
            "boxes": [list(box) for box in boxes],
        }

    @app.post("/api/ask")
    def ask(payload: AskRequest) -> dict[str, Any]:
        answer = use_service(lambda: service.ask(payload.question, payload.doc_ids))
        return {
            "answer": answer.text,
            "abstained": answer.abstained,
            "search_only": answer.search_only,
            "warnings": answer.warnings,
            "citations": [{"marker": c.marker, **passage(c.chunk)} for c in answer.citations],
            "hits": [hit(found) for found in answer.hits],
            "timings": {stage: round(seconds, 3) for stage, seconds in answer.timings.items()},
        }

    @app.post("/api/search")
    def search(payload: AskRequest) -> dict[str, Any]:
        found = use_service(lambda: service.search(payload.question, payload.doc_ids))
        return {"hits": [hit(one) for one in found]}

    if settings.web_dir.is_dir():  # last, so that no page of the site can hide an API route
        app.mount("/", StaticFiles(directory=settings.web_dir, html=True), name="web")
    return app


def _read(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


def _remember(path: Path, data: bytes) -> None:
    """Keep a picture for next time. A cache that cannot be written only costs time."""
    partial = path.with_suffix(".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial.write_bytes(data)
        os.replace(partial, path)  # a reader never sees half a file
    except OSError:
        with suppress(OSError):  # the folder itself may be the problem
            partial.unlink(missing_ok=True)
