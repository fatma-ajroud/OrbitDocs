"""`orbitdocs serve`: the web server for the site, the API and the page preview."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

import orbitdocs
from conftest import MakePdf, built_project, invoke
from orbitdocs.pipeline import RAGService

QUESTION = "What is the maximum mass of a 1U CubeSat?"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class Spy:
    """Stands in for `uvicorn.run` and for `RAGService.close`, and remembers the calls."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, run_error: Exception | None = None) -> None:
        self.runs: list[tuple[Any, dict[str, Any]]] = []
        self.closed: list[bool] = []
        real_close = RAGService.close

        def run(app: Any, **options: Any) -> None:
            self.runs.append((app, options))
            if run_error:
                raise run_error

        def close(service: RAGService) -> None:
            self.closed.append(True)
            real_close(service)

        monkeypatch.setattr(uvicorn, "run", run)
        monkeypatch.setattr(RAGService, "close", close)


def test_serve_gives_the_app_to_uvicorn_at_the_configured_address(
    tmp_path: Path, make_pdf: MakePdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    built_project(tmp_path, make_pdf)
    spy = Spy(monkeypatch)
    outcome = invoke(tmp_path, "serve", env={"ORBITDOCS_PORT": "8123"})
    assert outcome.exit_code == 0, outcome.output
    ((app, options),) = spy.runs
    assert (options["host"], options["port"]) == ("127.0.0.1", 8123)
    assert {"/api/ask", "/api/search", "/api/documents"} <= {route.path for route in app.routes}
    assert "http://127.0.0.1:8123" in outcome.output
    assert "first question" in outcome.output  # the models load on it, which takes a while
    assert "login" not in outcome.output  # nothing to warn about on this computer only
    assert spy.closed == [True]  # the index is let go when the server stops


def test_serve_lets_go_of_the_index_even_when_the_server_cannot_start(
    tmp_path: Path, make_pdf: MakePdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    built_project(tmp_path, make_pdf)
    spy = Spy(monkeypatch, run_error=OSError("address already in use"))
    outcome = invoke(tmp_path, "serve")
    assert outcome.exit_code != 0
    assert spy.closed == [True]


def test_serve_warns_when_it_listens_beyond_this_computer(
    tmp_path: Path, make_pdf: MakePdf, monkeypatch: pytest.MonkeyPatch
) -> None:
    built_project(tmp_path, make_pdf)
    spy = Spy(monkeypatch)
    outcome = invoke(tmp_path, "serve", env={"ORBITDOCS_HOST": "0.0.0.0"})
    assert outcome.exit_code == 0 and spy.runs[0][1]["host"] == "0.0.0.0"
    assert "no login" in outcome.output


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_serve_does_not_warn_when_it_listens_on_this_computer_only(
    tmp_path: Path, make_pdf: MakePdf, monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    built_project(tmp_path, make_pdf)
    spy = Spy(monkeypatch)
    outcome = invoke(tmp_path, "serve", env={"ORBITDOCS_HOST": host})
    assert outcome.exit_code == 0 and spy.runs[0][1]["host"] == host
    assert "login" not in outcome.output


@pytest.mark.parametrize(
    ("args", "code", "needle"),
    [({}, 1, "orbitdocs build"), ({"embedder": "nope"}, 2, "nope")],
)
def test_serve_says_what_is_missing_before_it_starts(
    tmp_path: Path,
    make_pdf: MakePdf,
    monkeypatch: pytest.MonkeyPatch,
    args: dict[str, str],
    code: int,
    needle: str,
) -> None:
    built_project(tmp_path, make_pdf)
    if not args:
        for folder in (tmp_path / "data" / "index").iterdir():
            _remove(folder)
        (tmp_path / "data" / "index").rmdir()
    spy = Spy(monkeypatch)
    outcome = invoke(tmp_path, "serve", **args)
    assert outcome.exit_code == code and needle in outcome.output
    assert spy.runs == []


def _remove(path: Path) -> None:
    if path.is_dir():
        for child in path.iterdir():
            _remove(child)
        path.rmdir()
    else:
        path.unlink()


def test_serve_answers_over_a_real_socket(tmp_path: Path, make_pdf: MakePdf) -> None:
    built_project(tmp_path, make_pdf)
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "index.html").write_text("<h1>OrbitDocs</h1>", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("not for the web", encoding="utf-8")
    port = free_port()
    environment = {
        **os.environ,
        "PYTHONPATH": str(Path(orbitdocs.__file__).resolve().parents[1]),
        "PYTHONIOENCODING": "utf-8",
        "ORBITDOCS_ROOT": str(tmp_path),
        "ORBITDOCS_EMBEDDER": "hashing-256",
        "ORBITDOCS_RERANKER": "lexical",
        "ORBITDOCS_PORT": str(port),
        # Nothing listens here, so `ask` falls back to the passages and no real model is used.
        "ORBITDOCS_LLM_BASE_URL": f"http://127.0.0.1:{free_port()}/v1",
    }
    server = subprocess.Popen(
        [sys.executable, "-c", "from orbitdocs.cli import app; app()", "serve"],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
    )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                health = httpx.get(f"{base}/api/health", timeout=2)
                break
            except httpx.TransportError:
                assert server.poll() is None, "the server stopped before it answered"
                assert time.monotonic() < deadline, "the server did not answer in 60 seconds"
                time.sleep(0.2)
        assert health.json() == {"status": "ok"}
        assert httpx.get(f"{base}/").text == "<h1>OrbitDocs</h1>"
        documents = httpx.get(f"{base}/api/documents").json()["documents"]
        assert [(d["id"], d["pages"]) for d in documents] == [("alpha", 1), ("beta", 1)]
        page = httpx.get(f"{base}/api/documents/alpha/pages/1.png")
        assert page.status_code == 200 and page.content.startswith(b"\x89PNG")
        hits = httpx.post(f"{base}/api/search", json={"question": QUESTION}).json()["hits"]
        assert hits and hits[0]["doc_id"] == "alpha"
        asked = httpx.post(f"{base}/api/ask", json={"question": QUESTION}, timeout=30).json()
        assert asked["search_only"] is True and asked["warnings"] == ["model_unavailable"]
        assert asked["hits"]
        for url in ("/api/documents/..%2F..%2Fsecret/pages/1.png", "/%2e%2e/secret.txt"):
            assert httpx.get(f"{base}{url}").status_code == 404
    finally:
        server.terminate()
        try:
            output = server.communicate(timeout=15)[0]
        except subprocess.TimeoutExpired:
            server.kill()
            output = server.communicate()[0]
    assert "Traceback" not in output, output
