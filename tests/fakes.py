"""Test doubles shared by several test files."""

import json
import time
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from orbitdocs.generate.llm import Usage


class FakeLLM:
    """Stands in for the model server: returns the given replies in order, and raises an item
    that is an exception. Every call is recorded, so tests can look at what was sent."""

    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[list[dict[str, str]], bool]] = []
        self.last_usage: Usage | None = None  # a test may set this to simulate a server report

    def complete(self, messages: Sequence[dict[str, str]], json_mode: bool = False) -> str:
        self.calls.append(([dict(m) for m in messages], json_mode))
        if not self._responses:
            raise AssertionError("FakeLLM was called more often than it has replies for")
        reply = self._responses.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeModelServer(ThreadingHTTPServer):
    """A real HTTP server on this computer that answers like an OpenAI-compatible model server.
    Set `status`, `payload` and `delay` to choose what the next requests get; `requests` lists
    what was sent: (path, JSON body, Authorization header)."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _ModelHandler)
        self.requests: list[tuple[str, dict[str, Any], str | None]] = []
        self.status = 200
        self.payload: dict[str, Any] = {}
        self.delay = 0.0

    def handle_error(self, request: Any, client_address: Any) -> None:
        pass  # the client hanging up (timeout test) is expected

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"


class _ModelHandler(BaseHTTPRequestHandler):
    server: FakeModelServer

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body, self.headers.get("Authorization")))
        time.sleep(self.server.delay)
        data = json.dumps(self.server.payload).encode()
        self.send_response(self.server.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        pass


def completion(
    content: str | None, prompt_tokens: int = 7, completion_tokens: int = 3
) -> dict[str, Any]:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
