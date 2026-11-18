"""Loop guards: small state machines that spot an agent that is stuck, cut off, or drifting.

Each guard is told what happened and answers with what the loop should do next; the loop owns
the actual messages and events. Guards are created fresh for every user request.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

CODE_CHANGING_TOOLS = frozenset({"write_file", "edit_file", "multi_edit", "move_file", "delete_file"})


class RepeatGuard:
    """The same tool call with the same result, again and again, is a loop."""

    NUDGE_AT = 3
    STOP_AT = 5

    def __init__(self) -> None:
        self._last: tuple[str, str, str] | None = None
        self._count = 0

    def record(self, name: str, arguments: str, output: str) -> str | None:
        signature = (name, arguments, output[:500])
        self._count = self._count + 1 if signature == self._last else 1
        self._last = signature
        if self._count == self.NUDGE_AT:
            return "nudge"
        if self._count >= self.STOP_AT:
            return "stop"
        return None

    @property
    def count(self) -> int:
        return self._count


class NoProgressGuard:
    """Steps where every tool call failed, with the same errors as a recent step.

    This catches a model that keeps trying slight variations of a call that cannot work.
    """

    NUDGE_AT = 2
    STOP_AT = 4
    WINDOW = 4

    def __init__(self) -> None:
        self._recent: deque[tuple[tuple[str, str], ...]] = deque(maxlen=self.WINDOW)
        self._stuck_steps = 0

    def end_step(self, calls: list[tuple[str, bool, str]]) -> str | None:
        """calls: (tool name, handler succeeded, output) for each call in the step."""
        if not calls or any(ok for _, ok, _ in calls):
            self._stuck_steps = 0
            self._recent.clear()
            return None
        fingerprint = tuple(sorted((name, out[:120]) for name, _, out in calls))
        repeated = fingerprint in self._recent
        self._recent.append(fingerprint)
        self._stuck_steps = self._stuck_steps + 1 if repeated else 0
        if self._stuck_steps >= self.STOP_AT:
            return "stop"
        if self._stuck_steps == self.NUDGE_AT:
            return "nudge"
        return None


class SlowProgressGuard:
    """Lots of time spent running things without changing any code."""

    LIMIT_SECONDS = 600.0
    MAX_NUDGES = 2

    def __init__(self, limit_seconds: float | None = None) -> None:
        self._limit = limit_seconds if limit_seconds is not None else self.LIMIT_SECONDS
        self._seconds = 0.0
        self._nudges = 0

    def record(self, name: str, ok: bool, seconds: float) -> str | None:
        if ok and name in CODE_CHANGING_TOOLS:
            self._seconds = 0.0
            return None
        self._seconds += seconds
        if self._seconds >= self._limit and self._nudges < self.MAX_NUDGES:
            self._nudges += 1
            minutes = round(self._seconds / 60)
            self._seconds = 0.0
            return (f"You have spent about {minutes} minutes running tools without changing any "
                    "code. Step back: state what you have learned, then make a concrete change, "
                    "or tell the user what is blocking you.")
        return None


@dataclass
class ContinuationController:
    """Answers cut off by the output limit are continued, a bounded number of times."""

    base: int = 3
    maximum: int = 10
    used: int = 0
    extra: int = 0  # raised while todos are pending

    def allowance(self) -> int:
        return min(self.base + self.extra, self.maximum)

    def try_continue(self) -> bool:
        if self.used >= self.allowance():
            return False
        self.used += 1
        return True


@dataclass
class TruncatedCallGuard:
    """A tool call whose arguments were cut off by the output limit gets one retry."""

    max_retries: int = 1
    used: int = 0

    def try_retry(self) -> bool:
        if self.used >= self.max_retries:
            return False
        self.used += 1
        return True


@dataclass
class TurnGuards:
    """All guards for one user request."""

    repeat: RepeatGuard = field(default_factory=RepeatGuard)
    no_progress: NoProgressGuard = field(default_factory=NoProgressGuard)
    slow: SlowProgressGuard = field(default_factory=SlowProgressGuard)
    continuation: ContinuationController = field(default_factory=ContinuationController)
    truncated: TruncatedCallGuard = field(default_factory=TruncatedCallGuard)
