"""OpenAI-compatible adapter (OpenRouter, Z.ai/GLM, any /chat/completions endpoint)."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from typing import Any

import openai
from openai import AsyncOpenAI

from pcoder.config import LLMConfig
from pcoder.provider.adapter import AuthRejected, LLMChunk, ProviderError, ToolCallDelta


def translate_chunk(raw: Any) -> LLMChunk:
    """Convert one SDK streaming chunk into a vendor-neutral LLMChunk."""
    out = LLMChunk()
    usage = getattr(raw, "usage", None)
    if usage is not None:
        details = getattr(usage, "prompt_tokens_details", None)
        extra = getattr(usage, "model_extra", None) or {}
        cost = extra.get("cost")  # OpenRouter reports the real dollar cost of each call
        out.usage = {
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "cached_tokens": getattr(details, "cached_tokens", 0) or 0,
            "cost_micro": round(float(cost) * 1_000_000) if isinstance(cost, int | float) else 0,
        }
    choices = getattr(raw, "choices", None) or []
    if not choices:
        return out
    choice = choices[0]
    out.finish_reason = getattr(choice, "finish_reason", None)
    delta = getattr(choice, "delta", None)
    if delta is None:
        return out
    out.text = getattr(delta, "content", None) or ""
    out.reasoning = (
        getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None) or ""
    )
    for tc in getattr(delta, "tool_calls", None) or []:
        fn = getattr(tc, "function", None)
        out.tool_calls.append(
            ToolCallDelta(
                index=getattr(tc, "index", 0) or 0,
                id=getattr(tc, "id", None),
                name=getattr(fn, "name", None) if fn else None,
                arguments=(getattr(fn, "arguments", None) or "") if fn else "",
            )
        )
    return out


class OpenAICompatAdapter:
    def __init__(self, cfg: LLMConfig, client: AsyncOpenAI | None = None) -> None:
        self._cfg = cfg
        self._client = client or AsyncOpenAI(base_url=cfg.base_url, api_key=cfg.api_key)

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        max_tokens: int,
        model: str | None = None,
    ) -> AsyncIterator[LLMChunk]:
        kwargs: dict[str, Any] = {
            "model": model or self._cfg.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            kwargs["tools"] = tools
        stream = None
        try:
            stream = await self._client.chat.completions.create(**kwargs)
            async for raw in stream:
                yield translate_chunk(raw)
        except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
            raise AuthRejected(str(exc)) from exc
        except openai.OpenAIError as exc:
            raise ProviderError(str(exc)) from exc
        finally:
            # Esc, a stall timeout or an error may abandon the stream half-way: close the HTTP
            # response now instead of leaving the connection open until garbage collection.
            if stream is not None:
                close = getattr(stream, "close", None)
                if close is not None:
                    with contextlib.suppress(Exception):
                        await close()


def build_adapter(cfg: LLMConfig) -> OpenAICompatAdapter:
    return OpenAICompatAdapter(cfg)
