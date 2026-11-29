"""Tests of the retry logic in the API client, using a stand-in client (no network)."""

from __future__ import annotations

from types import SimpleNamespace

import analystbench.client as client_mod
from analystbench.client import call_model


class RateLimitError(Exception):
    pass


class NotFoundError(Exception):
    pass


class APITimeoutError(Exception):
    pass


class _Resp:
    def model_dump(self):
        return {"choices": [{"message": {"content": "0.316"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 90, "completion_tokens": 4, "cost": 0.0001},
                "provider": "Anthropic", "model": "anthropic/claude-haiku-5.5-20261001"}


def _client(errors):
    """A client whose create() raises each error in turn, then succeeds."""
    calls = {"n": 0}

    def create(**kwargs):
        calls["n"] += 1
        if errors:
            raise errors.pop(0)
        return _Resp()

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def test_rate_limit_is_retried_then_succeeds(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    c, calls = _client([RateLimitError("429"), RateLimitError("429")])
    res = call_model(c, "x", "Anthropic", "hi")
    assert res.error is None and res.content == "0.316" and res.attempts == 3 and calls["n"] == 3
    assert res.model_returned.endswith("20261001")


def test_not_found_is_not_retried(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    c, calls = _client([NotFoundError("404 no endpoints")])
    res = call_model(c, "x", "Wrong", "hi")
    assert res.error_kind == "not_found" and calls["n"] == 1


def test_timeout_is_a_final_failure(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    c, calls = _client([APITimeoutError("slow")])
    res = call_model(c, "x", "Anthropic", "hi")
    assert res.error_kind == "timeout" and calls["n"] == 1


def test_gives_up_after_max_attempts(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    c, calls = _client([RateLimitError("429")] * 10)
    res = call_model(c, "x", "Anthropic", "hi", max_attempts=4)
    assert res.error_kind == "rate_limit" and calls["n"] == 4
