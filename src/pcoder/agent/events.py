"""Typed events yielded by the agent loop (shape follows the blueprint's 15-event set)."""

from __future__ import annotations

from typing import Any, Literal, TypedDict


class TokenEvent(TypedDict):
    type: Literal["token"]
    text: str


class ReasoningEvent(TypedDict):
    type: Literal["reasoning"]
    text: str


class StepStartEvent(TypedDict):
    type: Literal["step_start"]
    step: int


class ToolStartEvent(TypedDict):
    type: Literal["tool_start"]
    id: str
    name: str
    args: dict[str, Any]


class ToolOutputEvent(TypedDict):
    type: Literal["tool_output"]
    id: str
    text: str


class ToolEndEvent(TypedDict):
    type: Literal["tool_end"]
    id: str
    name: str
    ok: bool


class RetryEvent(TypedDict):
    type: Literal["retry"]
    reason: str
    attempt: int


class RecoveryEvent(TypedDict):
    type: Literal["recovery"]
    reason: str


class AskUserReadyEvent(TypedDict):
    type: Literal["ask_user_ready"]
    question: str


class PlanReadyEvent(TypedDict):
    type: Literal["plan_ready"]
    plan: str


class JobNoticeEvent(TypedDict):
    type: Literal["job_notice"]
    text: str


class ErrorEvent(TypedDict):
    type: Literal["error"]
    message: str


class DoneEvent(TypedDict):
    type: Literal["done"]
    stop_reason: str
    steps: int


class TraceStartedEvent(TypedDict):
    type: Literal["trace_started"]
    trace_id: str


class UsageEvent(TypedDict):
    type: Literal["usage"]
    prompt_tokens: int
    completion_tokens: int


class StatusEvent(TypedDict):
    """What the agent is doing between visible steps (for a status line; not a transcript entry)."""
    type: Literal["status"]
    text: str


AgentEvent = (
    TokenEvent
    | ReasoningEvent
    | StatusEvent
    | StepStartEvent
    | ToolStartEvent
    | ToolOutputEvent
    | ToolEndEvent
    | RetryEvent
    | RecoveryEvent
    | AskUserReadyEvent
    | PlanReadyEvent
    | JobNoticeEvent
    | ErrorEvent
    | DoneEvent
    | TraceStartedEvent
    | UsageEvent
)
