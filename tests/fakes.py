"""Test doubles shared by several test files."""

from collections.abc import Sequence


class FakeLLM:
    """Stands in for the model server: returns the given replies in order, and raises an item
    that is an exception. Every call is recorded, so tests can look at what was sent."""

    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[list[dict[str, str]], bool]] = []

    def complete(self, messages: Sequence[dict[str, str]], json_mode: bool = False) -> str:
        self.calls.append(([dict(m) for m in messages], json_mode))
        if not self._responses:
            raise AssertionError("FakeLLM was called more often than it has replies for")
        reply = self._responses.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply
