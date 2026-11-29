"""
Purpose : Test the API client's retries, rate limiter and deadline using stand-in
          streams, with no network calls.
Author  : Vijval Rallan
Date    : 2026-11-29
Checks  : a streamed reply is assembled with its usage; a rate limit is retried
          and then succeeds; a 404 is not retried; the client gives up after
          max_attempts; a slow stream is cut at the deadline; a silent stream is
          cut by the watchdog.
Run     : uv run pytest tests/test_client.py
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import analystbench.client as client_mod
from analystbench.client import call_model


class RateLimitError(Exception):
    pass


class NotFoundError(Exception):
    pass


class _Chunk:
    def __init__(self, d):
        self.d = d

    def model_dump(self):
        return self.d


class _Stream:
    """Yields content chunks then a usage chunk. `gap` seconds between chunks;
    `block` makes it hang (like a model thinking silently) until closed."""

    def __init__(self, text="0.316", gap=0.0, block=False):
        self.text, self.gap, self.block = text, gap, block
        self.closed = threading.Event()

    def __iter__(self):
        if self.block:
            self.closed.wait(10)
            raise RuntimeError("stream closed")
        for ch in self.text:
            if self.closed.is_set():
                raise RuntimeError("stream closed")
            time.sleep(self.gap)
            yield _Chunk(
                {
                    "provider": "Anthropic",
                    "model": "anthropic/claude-haiku-5.5-20261001",
                    "choices": [{"delta": {"content": ch}, "finish_reason": None}],
                }
            )
        yield _Chunk(
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 90, "completion_tokens": 4, "cost": 0.0001},
            }
        )

    def close(self):
        self.closed.set()


def _client(errors, stream_factory=_Stream):
    calls = {"n": 0}

    def create(**kwargs):
        calls["n"] += 1
        assert kwargs["stream"] is True
        if errors:
            raise errors.pop(0)
        return stream_factory()

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def test_streamed_reply_is_assembled_with_usage():
    c, _ = _client([])
    res = call_model(c, "x", "Anthropic", "hi", deadline_s=10)
    assert res.content == "0.316" and res.error is None
    assert res.cost_usd == 0.0001 and res.prompt_tokens == 90 and res.finish_reason == "stop"
    assert res.model_returned.endswith("20261001") and res.provider == "Anthropic"


def test_rate_limit_is_retried_then_succeeds(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    c, calls = _client([RateLimitError("429"), RateLimitError("429")])
    res = call_model(c, "x", "Anthropic", "hi")
    assert res.error is None and res.attempts == 3 and calls["n"] == 3


def test_not_found_is_not_retried(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    c, calls = _client([NotFoundError("404 no endpoints")])
    res = call_model(c, "x", "Wrong", "hi")
    assert res.error_kind == "not_found" and calls["n"] == 1


def test_gives_up_after_max_attempts(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    c, calls = _client([RateLimitError("429")] * 10)
    res = call_model(c, "x", "Anthropic", "hi", max_attempts=4)
    assert res.error_kind == "rate_limit" and calls["n"] == 4


def test_slow_stream_is_cut_at_deadline():
    c, _ = _client([], stream_factory=lambda: _Stream(text="x" * 100, gap=0.05))
    t0 = time.perf_counter()
    res = call_model(c, "x", "Anthropic", "hi", deadline_s=0.5, price_per_m=(1.0, 10.0))
    assert res.error_kind == "timeout" and res.content is None
    assert time.perf_counter() - t0 < 2
    assert res.cost_estimated and res.cost_usd > 0


def test_silent_stream_is_cut_by_watchdog():
    """A model that sends nothing while it thinks must still be stopped on time."""
    c, _ = _client([], stream_factory=lambda: _Stream(block=True))
    t0 = time.perf_counter()
    res = call_model(c, "x", "Anthropic", "hi", deadline_s=0.5)
    assert res.error_kind == "timeout"
    assert time.perf_counter() - t0 < 2
