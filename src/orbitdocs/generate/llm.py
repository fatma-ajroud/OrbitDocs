"""Calling the local model and reading what it sends back.

The model is asked for a small JSON object, `{"abstain": bool, "answer": str}`. Small local
models sometimes wrap it in text, a code fence or a thinking block, so `parse_reply` is tolerant
of that, and `generate_reply` asks once more when a reply still cannot be used. On a CPU a second
call costs about a minute, so the first reply is read as generously as is safe.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

import openai


class LLMUnavailable(Exception):
    """The model server cannot be used: it is not running, the model is missing, or it timed out.
    The message says what to do about it."""


class ModelNotPulled(LLMUnavailable):
    """The server answers, but it has no model of the configured name."""


class ReplyError(Exception):
    """The model answered, but not in the requested shape."""


@dataclass(frozen=True)
class Reply:
    abstain: bool
    answer: str


@dataclass(frozen=True)
class Usage:
    """How many tokens the server counted for one call."""

    prompt_tokens: int
    completion_tokens: int


# Longest answer asked for, in tokens. A cap matters on a CPU, where a rambling model would keep
# a person waiting for minutes (about 15 tokens per second was measured on one laptop).
MAX_ANSWER_TOKENS = 600
TEMPERATURE = 0.1

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _load_object(text: str) -> dict[str, Any]:
    """The JSON object in `text`: the whole text, or else what lies between the first `{` and the
    last `}`, which also removes a code fence or a sentence the model put around it."""
    candidates = [text]
    first, last = text.find("{"), text.rfind("}")
    if 0 <= first < last:
        candidates.append(text[first : last + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
        raise ReplyError("the reply is JSON but not an object")
    raise ReplyError("the reply is not valid JSON")


def parse_reply(raw: str) -> Reply:
    """Read a model reply. Raises `ReplyError`, whose message says what was wrong."""
    text = _THINK_BLOCK.sub("", raw)
    if "<think>" in text.lower():
        raise ReplyError("the reply stopped while the model was still thinking")
    data = _load_object(text.strip())
    abstain, answer = data.get("abstain"), data.get("answer")
    if not isinstance(abstain, bool):
        raise ReplyError('"abstain" must be true or false')
    if not isinstance(answer, str):
        raise ReplyError('"answer" must be a string')
    answer = answer.strip()
    if not abstain and not answer:
        raise ReplyError('"answer" is empty')
    return Reply(abstain, answer)


class LLMClient(Protocol):
    last_usage: Usage | None  # token counts of the latest call, when the server reports them

    def complete(self, messages: Sequence[dict[str, str]], json_mode: bool = False) -> str:
        """The text of the model's reply. `json_mode` asks the server to produce valid JSON."""
        ...


class OpenAICompatClient:
    """Any server that speaks the OpenAI chat API; Ollama on this computer by default."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 120.0,
        max_tokens: int = MAX_ANSWER_TOKENS,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.last_usage: Usage | None = None
        # No automatic retries: a retry would be a second long wait on a CPU.
        self._client = openai.OpenAI(
            base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0
        )

    def complete(self, messages: Sequence[dict[str, str]], json_mode: bool = False) -> str:
        extra: dict[str, Any] = {"response_format": {"type": "json_object"}} if json_mode else {}
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=cast(Any, list(messages)),
                temperature=TEMPERATURE,
                max_tokens=self.max_tokens,
                **extra,
            )
        except openai.APITimeoutError as exc:
            raise LLMUnavailable(
                f"the model did not answer within {self.timeout:g} s (the server is busy or too "
                "slow for this prompt)"
            ) from exc
        except openai.APIConnectionError as exc:
            raise LLMUnavailable(
                f"cannot reach the model server at {self.base_url}: start it (`ollama serve`)"
            ) from exc
        except openai.NotFoundError as exc:
            raise ModelNotPulled(
                f"the server has no model called {self.model!r}: run `ollama pull {self.model}`"
            ) from exc
        except openai.APIStatusError as exc:
            raise LLMUnavailable(
                f"the model server answered with status {exc.status_code}: {exc.message}"
            ) from exc
        except openai.OpenAIError as exc:
            raise LLMUnavailable(f"the model server failed: {exc}") from exc
        usage = response.usage
        self.last_usage = Usage(usage.prompt_tokens, usage.completion_tokens) if usage else None
        if not response.choices:
            return ""
        return response.choices[0].message.content or ""


def generate_reply(client: LLMClient, messages: Sequence[dict[str, str]]) -> Reply:
    """Ask for a reply; if it cannot be read, show the model the mistake and ask once more.

    Raises `ReplyError` after a second unusable reply, and lets `LLMUnavailable` through
    untouched (asking again would not help).
    """
    sent = [dict(m) for m in messages]
    raw = client.complete(sent, json_mode=True)
    try:
        return parse_reply(raw)
    except ReplyError as first_problem:
        retry = [
            *sent,
            {"role": "assistant", "content": raw},
            {
                "role": "user",
                "content": (
                    f"Your reply could not be used: {first_problem}. Reply again with only the "
                    'JSON object {"abstain": ..., "answer": ...}.'
                ),
            },
        ]
        return parse_reply(client.complete(retry, json_mode=True))
