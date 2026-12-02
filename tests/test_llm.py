"""The model client: reading its reply, calling an OpenAI-style server, and failing gently.

The server tests talk to a small real HTTP server on this computer, so the request that goes over
the wire is the one that is checked.
"""

import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from fakes import FakeLLM
from orbitdocs.generate.llm import (
    LLMUnavailable,
    OpenAICompatClient,
    Reply,
    ReplyError,
    generate_reply,
    parse_reply,
)

MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "question"}]
GOOD = '{"abstain": false, "answer": "A 1U CubeSat weighs up to 2 kg [C1]."}'


# --- parse_reply -------------------------------------------------------------------------------


def test_plain_json_is_read() -> None:
    assert parse_reply(GOOD) == Reply(False, "A 1U CubeSat weighs up to 2 kg [C1].")


def test_json_in_a_code_fence_is_read() -> None:
    assert parse_reply(f"```json\n{GOOD}\n```").abstain is False
    assert parse_reply(f"```\n{GOOD}\n```").answer.startswith("A 1U")


def test_a_thinking_block_before_the_json_is_dropped() -> None:
    raw = f"<think>The passages say {{2 kg}}.\nSo the answer is 2.</think>\n\n{GOOD}"
    assert parse_reply(raw).answer.startswith("A 1U")


def test_an_unfinished_thinking_block_is_an_error() -> None:
    with pytest.raises(ReplyError):
        parse_reply('<think>I am still thinking about {"abstain": false, "answer": "x"}')


def test_text_around_the_json_object_is_ignored() -> None:
    assert parse_reply(f"Sure, here it is: {GOOD} Hope that helps!").abstain is False


def test_accents_and_braces_inside_the_answer_survive() -> None:
    raw = json.dumps({"abstain": False, "answer": "Masse {max} : 2 kg [C1]. ¿Más? Größe"})
    assert parse_reply(raw).answer == "Masse {max} : 2 kg [C1]. ¿Más? Größe"


def test_the_answer_is_trimmed() -> None:
    assert parse_reply('{"abstain": false, "answer": "  hi [C1]  "}').answer == "hi [C1]"


def test_an_abstain_reply_may_have_an_empty_answer() -> None:
    assert parse_reply('{"abstain": true, "answer": ""}') == Reply(True, "")


@pytest.mark.parametrize(
    "raw",
    [
        '{"abstain": false, "answer": ""}',
        '{"abstain": false, "answer": "   "}',
        "I think a 1U CubeSat weighs 2 kg.",
        "",
        "[1, 2]",
        '{"answer": "no abstain key"}',
        '{"abstain": "false", "answer": "x"}',
        '{"abstain": false, "answer": 5}',
        '{"abstain": false}',
    ],
)
def test_a_reply_that_is_not_the_expected_shape_is_an_error(raw: str) -> None:
    with pytest.raises(ReplyError):
        parse_reply(raw)


# --- generate_reply ----------------------------------------------------------------------------


def test_a_good_first_reply_costs_one_call_in_json_mode() -> None:
    llm = FakeLLM([GOOD])
    assert generate_reply(llm, MESSAGES).abstain is False
    assert len(llm.calls) == 1
    assert llm.calls[0][1] is True


def test_a_bad_reply_is_retried_once_with_the_mistake_shown_to_the_model() -> None:
    llm = FakeLLM(["not json at all", GOOD])
    reply = generate_reply(llm, MESSAGES)
    assert reply.answer.startswith("A 1U")
    assert len(llm.calls) == 2
    second = llm.calls[1][0]
    assert second[: len(MESSAGES)] == MESSAGES
    assert second[-2] == {"role": "assistant", "content": "not json at all"}
    assert second[-1]["role"] == "user" and "JSON" in second[-1]["content"]


def test_two_bad_replies_in_a_row_are_an_error() -> None:
    llm = FakeLLM(["nope", "still nope"])
    with pytest.raises(ReplyError):
        generate_reply(llm, MESSAGES)
    assert len(llm.calls) == 2


def test_an_unavailable_model_is_not_retried() -> None:
    llm = FakeLLM([LLMUnavailable("down"), GOOD])
    with pytest.raises(LLMUnavailable):
        generate_reply(llm, MESSAGES)
    assert len(llm.calls) == 1


def test_the_callers_messages_are_not_modified_by_the_retry() -> None:
    messages = [dict(m) for m in MESSAGES]
    generate_reply(FakeLLM(["nope", GOOD]), messages)
    assert messages == MESSAGES


# --- OpenAICompatClient against a real local server --------------------------------------------


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.requests: list[tuple[str, dict[str, Any], str | None]] = []
        self.status = 200
        self.payload: dict[str, Any] = {}
        self.delay = 0.0

    def handle_error(self, request: Any, client_address: Any) -> None:
        pass  # the client hanging up (timeout test) is expected

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"


class _Handler(BaseHTTPRequestHandler):
    server: _Server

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


@pytest.fixture
def server() -> Iterator[_Server]:
    srv = _Server()
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()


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


def test_the_request_has_the_model_messages_low_temperature_and_json_mode(server: _Server) -> None:
    server.payload = completion(GOOD)
    client = OpenAICompatClient(server.base_url, "secret-key", "gemma3:4b")
    assert client.complete(MESSAGES, json_mode=True) == GOOD
    path, body, auth = server.requests[0]
    assert path == "/v1/chat/completions"
    assert body["model"] == "gemma3:4b"
    assert body["messages"] == MESSAGES
    assert body["temperature"] == 0.1
    assert body["max_tokens"] == 600
    assert body["response_format"] == {"type": "json_object"}
    assert auth == "Bearer secret-key"


def test_without_json_mode_no_response_format_is_sent(server: _Server) -> None:
    server.payload = completion("The documents do not say.")
    client = OpenAICompatClient(server.base_url, "k", "m")
    assert client.complete(MESSAGES) == "The documents do not say."
    assert "response_format" not in server.requests[0][1]


def test_the_token_counts_of_the_last_call_are_kept(server: _Server) -> None:
    server.payload = completion("ok", prompt_tokens=2301, completion_tokens=88)
    client = OpenAICompatClient(server.base_url, "k", "m")
    assert client.last_usage is None
    client.complete(MESSAGES)
    assert client.last_usage is not None
    assert (client.last_usage.prompt_tokens, client.last_usage.completion_tokens) == (2301, 88)


def test_a_reply_with_no_content_comes_back_empty(server: _Server) -> None:
    server.payload = completion(None)
    assert OpenAICompatClient(server.base_url, "k", "m").complete(MESSAGES) == ""


def test_a_server_that_is_not_running_is_reported_as_unavailable() -> None:
    probe = _Server()
    url = probe.base_url
    probe.server_close()  # nothing listens on this port any more
    with pytest.raises(LLMUnavailable, match="127.0.0.1"):
        OpenAICompatClient(url, "k", "m").complete(MESSAGES)


def test_a_model_that_is_not_pulled_says_how_to_pull_it(server: _Server) -> None:
    server.status = 404
    server.payload = {"error": {"message": "model 'nope' not found", "type": "api_error"}}
    with pytest.raises(LLMUnavailable, match="ollama pull nope"):
        OpenAICompatClient(server.base_url, "k", "nope").complete(MESSAGES)


def test_a_server_error_is_reported_as_unavailable_with_its_message(server: _Server) -> None:
    server.status = 500
    server.payload = {"error": {"message": "out of memory", "type": "api_error"}}
    with pytest.raises(LLMUnavailable, match="out of memory"):
        OpenAICompatClient(server.base_url, "k", "m").complete(MESSAGES)
    assert len(server.requests) == 1  # never asked again: a retry is another long wait on a CPU


def test_a_server_that_answers_too_slowly_is_reported_with_the_time_limit(server: _Server) -> None:
    server.payload = completion("late")
    server.delay = 0.8
    client = OpenAICompatClient(server.base_url, "k", "m", timeout=0.2)
    with pytest.raises(LLMUnavailable, match="0.2"):
        client.complete(MESSAGES)
