"""Scripted fake provider for tests (no network)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from pcoder.provider.adapter import LLMChunk, ToolCallDelta


class FakeAdapter:
    """Each script entry is one LLM call: a list of LLMChunk, or an Exception to raise first."""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.calls = 0
        self.models: list[str | None] = []  # model override used by each call
        self.tools_seen: list[list[str]] = []  # tool names offered on each call

    async def stream_chat(
        self, messages: list[dict[str, Any]], tools: Any, *, max_tokens: int,
        model: str | None = None,
    ) -> AsyncIterator[LLMChunk]:
        entry = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        self.models.append(model)
        self.tools_seen.append([t["function"]["name"] for t in tools] if tools else [])
        for item in entry:
            if isinstance(item, Exception):
                raise item
            yield item


def text(s: str) -> list[LLMChunk]:
    return [LLMChunk(text=s), LLMChunk(finish_reason="stop", usage={"prompt_tokens": 5, "completion_tokens": 2})]


def tool_call(name: str, args_json: str, call_id: str = "c1") -> list[LLMChunk]:
    half = len(args_json) // 2
    return [
        LLMChunk(tool_calls=[ToolCallDelta(0, call_id, name, args_json[:half])]),
        LLMChunk(tool_calls=[ToolCallDelta(0, None, None, args_json[half:])]),
        LLMChunk(finish_reason="tool_calls"),
    ]
