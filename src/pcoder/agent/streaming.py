"""LLM streaming wrapper: backoff retry, silence watchdog, cancellation race."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from pcoder.provider.adapter import (
    CONTEXT_OVERFLOW,
    AuthRejected,
    LLMChunk,
    ProviderAdapter,
    ProviderError,
)

RETRY_MAX = 3
RETRY_BASE_DELAY = 1.0
CHUNK_TIMEOUT = 180.0


class StreamInterrupted(Exception):
    """The stream failed after output had already started; caller decides how to continue."""


class Cancelled(Exception):
    """Cancellation event fired while streaming."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class LLMResponse:
    text: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, int] | None = None


# Stream items: ("token"|"reasoning", text) | ("retry", (reason, attempt)) | ("final", LLMResponse)
StreamItem = tuple[str, Any]


class LLMStreamer:
    def __init__(
        self,
        adapter: ProviderAdapter,
        *,
        retry_max: int = RETRY_MAX,
        base_delay: float = RETRY_BASE_DELAY,
        chunk_timeout: float = CHUNK_TIMEOUT,
    ) -> None:
        self._adapter = adapter
        self._retry_max = retry_max
        self._base_delay = base_delay
        self._chunk_timeout = chunk_timeout

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        max_tokens: int,
        cancellation: asyncio.Event | None = None,
        model: str | None = None,
    ) -> AsyncIterator[StreamItem]:
        attempt = 0
        while True:
            started = False
            acc = _Accumulator()
            try:
                extra = {"model": model} if model else {}
                it = self._adapter.stream_chat(
                    messages, tools, max_tokens=max_tokens, **extra
                ).__aiter__()
                while True:
                    try:
                        chunk = await self._next(it, cancellation)
                    except StopAsyncIteration:
                        break
                    started = True
                    if chunk.text:
                        yield ("token", chunk.text)
                    if chunk.reasoning:
                        yield ("reasoning", chunk.reasoning)
                    acc.add(chunk)
                yield ("final", acc.build())
                return
            except (AuthRejected, Cancelled):
                raise
            except (TimeoutError, ProviderError) as exc:
                if started:
                    raise StreamInterrupted(str(exc) or type(exc).__name__) from exc
                attempt += 1
                if CONTEXT_OVERFLOW.search(str(exc)) or attempt > self._retry_max:
                    raise ProviderError(str(exc) or "stream timed out") from exc
                yield ("retry", (str(exc) or "timeout", attempt))
                await self._sleep(self._base_delay * 2 ** (attempt - 1), cancellation)

    async def _next(self, it: Any, cancellation: asyncio.Event | None) -> LLMChunk:
        nxt = asyncio.ensure_future(it.__anext__())
        waiters: set[asyncio.Future[Any]] = {nxt}
        cancel_task = None
        if cancellation is not None:
            cancel_task = asyncio.ensure_future(cancellation.wait())
            waiters.add(cancel_task)
        try:
            done, _ = await asyncio.wait(
                waiters, timeout=self._chunk_timeout, return_when=asyncio.FIRST_COMPLETED
            )
            if not done:
                raise TimeoutError(f"no data for {self._chunk_timeout}s")
            if cancel_task is not None and cancel_task in done and nxt not in done:
                raise Cancelled()
            return nxt.result()
        finally:
            for t in waiters:
                if not t.done():
                    t.cancel()

    async def _sleep(self, delay: float, cancellation: asyncio.Event | None) -> None:
        if cancellation is None:
            await asyncio.sleep(delay)
            return
        try:
            await asyncio.wait_for(cancellation.wait(), timeout=delay)
        except TimeoutError:
            return
        raise Cancelled()


class _Accumulator:
    def __init__(self) -> None:
        self.text: list[str] = []
        self.reasoning: list[str] = []
        self.calls: dict[int, ToolCall] = {}
        self.finish: str | None = None
        self.usage: dict[str, int] | None = None

    def add(self, c: LLMChunk) -> None:
        if c.text:
            self.text.append(c.text)
        if c.reasoning:
            self.reasoning.append(c.reasoning)
        for d in c.tool_calls:
            call = self.calls.setdefault(d.index, ToolCall(id="", name="", arguments=""))
            if d.id:
                call.id = d.id
            if d.name:
                call.name = d.name
            call.arguments += d.arguments
        if c.finish_reason:
            self.finish = c.finish_reason
        if c.usage:
            self.usage = c.usage

    def build(self) -> LLMResponse:
        calls = [self.calls[i] for i in sorted(self.calls)]
        for n, call in enumerate(calls):
            if not call.id:
                call.id = f"call_{n}"
        return LLMResponse(
            text="".join(self.text),
            reasoning="".join(self.reasoning),
            tool_calls=calls,
            finish_reason=self.finish,
            usage=self.usage,
        )
