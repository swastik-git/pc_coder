"""Token estimation: exact counting with tiktoken, calibrated against what the provider reports.

The provider's own usage numbers are the truth, but they only arrive after a request. The
estimator counts messages locally (so compaction and the status bar know where we are) and
learns a correction factor from each real response, because different models tokenize a little
differently from tiktoken's cl100k encoding.
"""

from __future__ import annotations

import json
import math
from typing import Any

MIN_SCALE, MAX_SCALE = 0.5, 2.5
MAX_CACHE = 4096


class TokenEstimator:
    def __init__(self) -> None:
        self._enc: Any = None
        try:
            import tiktoken

            self._enc = tiktoken.get_encoding("cl100k_base")
        except Exception:  # noqa: BLE001 - offline or tiktoken missing: fall back to characters
            self._enc = None
        self.scale = 1.0
        self._text_cache: dict[str, int] = {}
        self._message_cache: dict[int, tuple[tuple[int, int, str], int]] = {}
        self._tools_cache: tuple[int, int] = (-1, 0)

    @property
    def exact(self) -> bool:
        return self._enc is not None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._enc is None:
            return math.ceil(len(text) / 3.5)
        cached = self._text_cache.get(text) if len(text) < 20_000 else None
        if cached is not None:
            return cached
        n = len(self._enc.encode(text, disallowed_special=()))
        if len(text) < 20_000:
            if len(self._text_cache) >= MAX_CACHE:
                self._text_cache.clear()
            self._text_cache[text] = n
        return n

    def message_tokens(self, message: dict[str, Any]) -> int:
        content = message.get("content")
        calls = message.get("tool_calls")
        fingerprint = (len(content) if isinstance(content, str) else 0,
                       len(json.dumps(calls)) if calls else 0, str(message.get("role")))
        cached = self._message_cache.get(id(message))
        if cached and cached[0] == fingerprint:
            return cached[1]
        n = 4 + self.count(json.dumps(message, ensure_ascii=False))
        if len(self._message_cache) >= MAX_CACHE:
            self._message_cache.clear()
        self._message_cache[id(message)] = (fingerprint, n)
        return n

    def raw_messages(self, messages: list[dict[str, Any]]) -> int:
        return sum(self.message_tokens(m) for m in messages)

    def raw_tools(self, specs: list[dict[str, Any]] | None) -> int:
        if not specs:
            return 0
        text = json.dumps(specs, ensure_ascii=False)
        if self._tools_cache[0] != len(text):
            self._tools_cache = (len(text), self.count(text))
        return self._tools_cache[1]

    def estimate(self, raw: int) -> int:
        return round(raw * self.scale)

    def observe(self, raw_estimate: int, actual: int) -> None:
        """Learn from a real response: nudge the scale toward actual / estimated."""
        if raw_estimate < 200 or actual <= 0:
            return
        ratio = actual / raw_estimate
        self.scale = min(MAX_SCALE, max(MIN_SCALE, 0.6 * self.scale + 0.4 * ratio))
