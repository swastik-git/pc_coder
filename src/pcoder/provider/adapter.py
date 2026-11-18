"""Provider seam: vendor-neutral chunk types and the adapter protocol."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol


class AuthRejected(Exception):
    """The provider rejected our credentials (HTTP 401/403). Never retried."""


class ProviderError(Exception):
    """A retryable provider/transport failure."""


# Provider wording for "the request was bigger than the model's context window". Retrying the same
# request cannot help; the conversation has to shrink first.
CONTEXT_OVERFLOW = re.compile(
    r"context[ _]length|context[ _]window|maximum context|too many tokens|prompt is too long|"
    r"input is too long|reduce the length|exceeds? the (?:model'?s )?(?:max|limit)|"
    r"context_length_exceeded|request too large", re.IGNORECASE)


@dataclass
class ToolCallDelta:
    index: int
    id: str | None = None
    name: str | None = None
    arguments: str = ""


@dataclass
class LLMChunk:
    text: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCallDelta] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, int] | None = None


class ProviderAdapter(Protocol):
    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        max_tokens: int,
        model: str | None = None,
    ) -> AsyncIterator[LLMChunk]: ...
