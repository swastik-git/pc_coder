"""Token estimation: exact counting with tiktoken, calibrated against what the provider reports.

The provider's own usage numbers are the truth, but they only arrive after a request. The
estimator counts messages locally (so compaction and the status bar know where we are) and
learns a correction factor from each real response, because different models tokenize a little
differently from tiktoken's cl100k encoding.

Loading tiktoken's encoding takes about half a second, so it is loaded once per process in a
background thread. Exact counts wait for it; the status bar can ask for an approximate count
instead, so the screen never waits.
"""

from __future__ import annotations

import json
import math
import threading
from typing import Any

MIN_SCALE, MAX_SCALE = 0.5, 2.5
MAX_CACHE = 4096
CHARS_PER_TOKEN = 3.5  # used only while the encoding loads, or when tiktoken is unavailable

_encoding: Any = None
_ready = threading.Event()
_started = False
_start_lock = threading.Lock()


def _load() -> None:
    global _encoding
    try:
        import tiktoken

        _encoding = tiktoken.get_encoding("cl100k_base")
    except Exception:  # noqa: BLE001 - offline or tiktoken missing: fall back to characters
        _encoding = None
    finally:
        _ready.set()


def preload() -> None:
    """Start loading the encoding in the background (once per process)."""
    global _started
    with _start_lock:
        if _started:
            return
        _started = True
    threading.Thread(target=_load, name="tiktoken-load", daemon=True).start()


def _encoder(wait: bool) -> Any:
    preload()
    if wait:
        _ready.wait()
    return _encoding if _ready.is_set() else None


class TokenEstimator:
    def __init__(self) -> None:
        preload()
        self.scale = 1.0
        self._text_cache: dict[str, int] = {}
        self._message_cache: dict[int, tuple[tuple[int, int, str], int]] = {}
        self._tools_cache: tuple[Any, int] = (None, 0)

    @property
    def exact(self) -> bool:
        return _encoder(wait=True) is not None

    def count(self, text: str, *, approximate_ok: bool = False) -> int:
        if not text:
            return 0
        enc = _encoder(wait=not approximate_ok)
        if enc is None:
            return math.ceil(len(text) / CHARS_PER_TOKEN)  # not cached: exact counts come later
        cached = self._text_cache.get(text) if len(text) < 20_000 else None
        if cached is not None:
            return cached
        n = len(enc.encode(text, disallowed_special=()))
        if len(text) < 20_000:
            if len(self._text_cache) >= MAX_CACHE:
                self._text_cache.clear()
            self._text_cache[text] = n
        return n

    @staticmethod
    def _fingerprint(message: dict[str, Any]) -> tuple[int, int, str]:
        content = message.get("content")
        calls = message.get("tool_calls") or ()
        call_size = sum(len(str(c.get("function", {}).get("arguments", ""))) + len(str(c.get("id", "")))
                        for c in calls if isinstance(c, dict))
        return (len(content) if isinstance(content, str) else 0, call_size + len(calls),
                str(message.get("role")))

    def message_tokens(self, message: dict[str, Any], *, approximate_ok: bool = False) -> int:
        fingerprint = self._fingerprint(message)
        cached = self._message_cache.get(id(message))
        if cached and cached[0] == fingerprint:
            return cached[1]
        exact = _encoder(wait=not approximate_ok) is not None
        n = 4 + self.count(json.dumps(message, ensure_ascii=False), approximate_ok=approximate_ok)
        if exact:
            if len(self._message_cache) >= MAX_CACHE:
                self._message_cache.clear()
            self._message_cache[id(message)] = (fingerprint, n)
        return n

    def raw_messages(self, messages: list[dict[str, Any]], *, approximate_ok: bool = False) -> int:
        return sum(self.message_tokens(m, approximate_ok=approximate_ok) for m in messages)

    def raw_tools(self, specs: list[dict[str, Any]] | None, *, approximate_ok: bool = False) -> int:
        if not specs:
            return 0
        # The specs list is rebuilt every request around the same schema objects (one per tool);
        # it only changes when tools are added or the mode changes. Keying on those objects
        # avoids serialising every schema on every call.
        key = tuple(id(s.get("function")) for s in specs)
        if self._tools_cache[0] == key:
            return self._tools_cache[1]
        exact = _encoder(wait=not approximate_ok) is not None
        n = self.count(json.dumps(specs, ensure_ascii=False), approximate_ok=approximate_ok)
        if exact:
            self._tools_cache = (key, n)
        return n

    def estimate(self, raw: int) -> int:
        return round(raw * self.scale)

    def observe(self, raw_estimate: int, actual: int) -> None:
        """Learn from a real response: nudge the scale toward actual / estimated."""
        if raw_estimate < 200 or actual <= 0:
            return
        ratio = actual / raw_estimate
        self.scale = min(MAX_SCALE, max(MIN_SCALE, 0.6 * self.scale + 0.4 * ratio))
