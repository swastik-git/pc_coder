"""Minimal agent loop: stream -> collect tool calls -> execute -> repeat."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any

from pcoder.agent.events import AgentEvent
from pcoder.agent.guards import RepeatGuard, TurnGuards
from pcoder.agent.streaming import Cancelled, LLMStreamer, StreamInterrupted
from pcoder.provider.adapter import CONTEXT_OVERFLOW, AuthRejected, ProviderError
from pcoder.security import fence, redact
from pcoder.tokens import TokenEstimator

log = logging.getLogger("pcoder.loop")

MAX_STEPS = 200
MAX_EMPTY_RETRIES = 2
MAX_OVERFLOW_RECOVERIES = 2
DUPLICATE_TOOL_OUTPUT = "[identical output appears again later in the conversation]"
CLEARED_TOOL_OUTPUT = "[old tool output cleared to save context]"
CANCELLED_TOOL_OUTPUT = "[not run: the user cancelled the request]"
ZERO_USAGE = {"prompt": 0, "completion": 0, "cached": 0, "cost_micro": 0}
KEEP_FULL_RESULTS = 4  # newest tool results kept in full each step
SHRINK_TO_CHARS = 800  # older results are cut to this many characters (head and tail)
SHRUNK_MARK = "... [older tool output shortened:"

# Plan mode: the agent may only use read-only tools, then hands in a plan for approval.
DEFAULT_PLAN_TOOLS = frozenset({
    "read_file", "list_dir", "find_files", "search_content", "git_status", "git_diff", "git_log",
    "git_blame", "web_search", "web_fetch", "todo_read", "todo_write", "ask_user",
    "recall_context", "read_context_chunk", "project_map", "code_outline", "find_definition",
    "find_references", "search_symbols", "find_code", "related_files", "project_info",
    "dispatch_agent", "list_jobs", "job_output", "load_skill",
})
PLAN_TOOL = {
    "name": "submit_plan",
    "description": "Submit your finished plan for the user to approve. Call this once you have "
                   "investigated enough.",
    "parameters": {"type": "object", "properties": {
        "plan": {"type": "string", "description": "the steps, files to change, and how to verify"}},
        "required": ["plan"]},
}
PLAN_PREFIX = (
    "[PLAN MODE: investigate with the read-only tools, then call submit_plan with a concise plan "
    "(steps, files to change, how you will verify). Do not change anything yet.]" + chr(10)
)
APPROVED_TEXT = "The plan is approved. Carry it out now, then verify it."
REPEAT_NUDGE_AT = RepeatGuard.NUDGE_AT
REPEAT_STOP_AT = RepeatGuard.STOP_AT
TRUNCATED_NUDGE = (
    "Your last tool call was cut off because the reply hit the output limit, so it was not run. "
    "Retry with smaller pieces: write big files in parts, or use edit_file for changes."
)
CONTINUE_TEXT = "Continue exactly where you stopped."
MAX_VERIFY_RETRIES = 2  # how many times failed checks may send the agent back to fix things
KEEP_RECENT = 6  # newest messages kept verbatim when older ones are summarised
COMPACT_AT = 0.7  # summarise when the estimate reaches this share of the context limit
COMPACT_INPUT_CHARS = 60_000  # most recent part of the old transcript sent to the summariser
COMPACT_MAX_TOKENS = 2500  # headroom for models that reason before answering
SUMMARY_PROMPT = (
    "You summarise a coding session so work can continue. Write concise markdown with these "
    "sections: ## Goal, ## Decisions, ## Files changed, ## Test status, ## Open issues. "
    "Keep exact file paths, function names and error messages. Do not invent details."
)

ToolHandler = Callable[[dict[str, Any]], str | Awaitable[str]]


@dataclass
class ToolDef:
    name: str
    schema: dict[str, Any]  # OpenAI "function" schema: {name, description, parameters}
    handler: ToolHandler
    untrusted: bool = False  # True if output comes from files, commands or the web
    read_only: bool = False  # safe to run in parallel with other read-only calls


class AgentLoop:
    def __init__(
        self,
        streamer: LLMStreamer,
        tools: list[ToolDef] | None = None,
        *,
        system_prompt: str = "You are a careful coding assistant.",
        max_steps: int = MAX_STEPS,
        max_tokens: int = 8192,
        context_limit: int | None = None,
        token_budget: int | None = None,
        on_turn_start: Callable[[], None] | None = None,
        before_done: Callable[[], str | None] | None = None,
        budget_check: Callable[[], str | None] | None = None,
        on_usage: Callable[[int, int, int, int], None] | None = None,
        on_compact: Callable[[list[dict[str, Any]]], None] | None = None,
        summary_model: str | None = None,
        plan_tools: Iterable[str] | None = None,
        notices: Callable[[], list[str]] | None = None,
        preamble: Callable[[], str] | None = None,
        pending_todos: Callable[[], int] | None = None,
        slow_progress_seconds: float | None = None,
        context_hint: Callable[[str], str] | None = None,
    ) -> None:
        self._context_hint = context_hint
        self._cancellation: asyncio.Event | None = None  # the current request's, for summaries
        self._notices = notices
        self._preamble = preamble
        self._pending_todos = pending_todos
        self._slow_seconds = slow_progress_seconds
        self._plan_tools = frozenset(plan_tools) if plan_tools is not None else DEFAULT_PLAN_TOOLS
        self.mode = "execute"  # "plan" restricts the agent to read-only tools
        self.pending_plan: str | None = None
        self._skip_compaction_until = 0  # set after an empty summary, to avoid retrying every step
        self._summary_model = summary_model
        self._budget_check = budget_check
        self._on_usage = on_usage
        self._on_compact = on_compact
        self._on_turn_start = on_turn_start
        self._before_done = before_done
        self._streamer = streamer
        self._tools = {t.name: t for t in (tools or [])}
        self._system = system_prompt
        self._max_steps = max_steps
        self._max_tokens = max_tokens
        self._context_limit = context_limit
        self._token_budget = token_budget
        self._budget_warned = False
        self.usage_total: dict[str, int] = dict(ZERO_USAGE)
        self.last_usage: dict[str, int] = {}  # the most recent model call, for the status bar
        self._estimator = TokenEstimator()
        self._sent_raw = 0  # our own count of the last request, compared with the real one
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]

    def total_tokens(self) -> int:
        return self.usage_total.get("prompt", 0) + self.usage_total.get("completion", 0)

    def reset_budget(self) -> None:
        """Clear the spend counter (explicit user override after hitting the budget)."""
        self.usage_total = dict(ZERO_USAGE)
        self._budget_warned = False

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": self._system}]

    def load_messages(self, saved: list[dict[str, Any]]) -> None:
        """Restore a saved conversation, but always use the current system prompt."""
        body = [m for m in saved if m.get("role") != "system"]
        self.messages = [{"role": "system", "content": self._system}] + body

    def estimate_tokens(self, *, approximate_ok: bool = False) -> int:
        """Tokens the next request would use (messages plus tool definitions), calibrated.
        approximate_ok: do not wait for the tokenizer to finish loading (for display only)."""
        raw = (self._estimator.raw_messages(self.messages, approximate_ok=approximate_ok)
               + self._estimator.raw_tools(self._tool_specs(), approximate_ok=approximate_ok))
        return self._estimator.estimate(raw)

    def shrink_old_tool_output(
        self, keep_recent: int = KEEP_FULL_RESULTS, limit: int = SHRINK_TO_CHARS
    ) -> int:
        """Cut long tool results, except the newest few, down to a head and a tail.

        This runs every step, so the context grows more slowly than waiting for the limit.
        The model can always read a file or rerun a command again if it needs the detail.
        """
        indexes = [i for i, m in enumerate(self.messages) if m.get("role") == "tool"]
        older = indexes[:-keep_recent] if keep_recent else indexes
        shrunk = 0
        for i in older:
            content = self.messages[i].get("content")
            if isinstance(content, str) and len(content) > limit + 200 and SHRUNK_MARK not in content:
                half = limit // 2
                removed = len(content) - limit
                head, tail = content[:half], content[-half:]
                self.messages[i]["content"] = (
                    head + "\n" + f"{SHRUNK_MARK} {removed} chars removed] ..." + "\n" + tail
                )
                shrunk += 1
        return shrunk

    def prune_duplicate_tool_output(self, min_chars: int = 400) -> int:
        """Replace a long tool result that appears again later (same file read twice, same test
        output) by a short pointer; only the newest copy stays."""
        last: dict[str, int] = {}
        for i, m in enumerate(self.messages):
            content = m.get("content")
            if m.get("role") == "tool" and isinstance(content, str) and len(content) >= min_chars:
                last[content] = i
        pruned = 0
        for i, m in enumerate(self.messages):
            content = m.get("content")
            if (m.get("role") == "tool" and isinstance(content, str) and content in last
                    and last[content] != i):
                m["content"] = DUPLICATE_TOOL_OUTPUT
                pruned += 1
        return pruned

    def trim_old_tool_output(self, keep_recent: int = 6) -> int:
        """Clear old tool results once the conversation nears the context limit.

        Only the content of old tool messages is replaced; the message structure stays
        intact, so tool-call pairing remains valid. Returns how many results were cleared.
        """
        if not self._context_limit or self.estimate_tokens() < 0.7 * self._context_limit:
            return 0
        cleared = 0
        for m in self.messages[: max(len(self.messages) - keep_recent, 0)]:
            if m.get("role") == "tool" and m.get("content") != CLEARED_TOOL_OUTPUT:
                m["content"] = CLEARED_TOOL_OUTPUT
                cleared += 1
        return cleared

    def _needs_compaction(self) -> bool:
        return (
            bool(self._context_limit)
            and len(self.messages) > KEEP_RECENT + 2
            and len(self.messages) >= self._skip_compaction_until
            and self.estimate_tokens() >= COMPACT_AT * self._context_limit  # type: ignore[operator]
        )

    async def _compact(self) -> str:
        """Replace older messages with a model-written summary. The originals are archived."""
        split = max(len(self.messages) - KEEP_RECENT, 1)
        while split < len(self.messages) and self.messages[split]["role"] == "tool":
            split += 1  # never start the kept part with a tool result whose call was removed
        old = self.messages[1:split]
        if not old:
            return "nothing to summarise"
        transcript = json.dumps(old, ensure_ascii=False)[-COMPACT_INPUT_CHARS:]
        request = [
            {"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user", "content": transcript},
        ]
        summary = ""
        # Try the cheaper summary model first, then the main model: some models spend the whole
        # token budget on hidden reasoning and return nothing, and an empty summary must never
        # replace the conversation.
        for model in ([self._summary_model, None] if self._summary_model else [None]):
            final = None
            async for kind, payload in self._streamer.stream(
                request, None, max_tokens=COMPACT_MAX_TOKENS, model=model,
                cancellation=self._cancellation,  # Esc also stops a long summary
            ):
                if kind == "final":
                    final = payload
            if final is not None and final.usage:
                self._count_usage(final.usage)
            summary = final.text.strip() if final is not None else ""
            if summary:
                break
        if not summary:
            self._skip_compaction_until = len(self.messages) + 10
            return "the summary came back empty, so the full conversation was kept"
        if self._on_compact:
            self._on_compact(old)
        self.messages = [
            self.messages[0],
            {"role": "user", "content": "Summary of earlier work in this session "
             "(full history archived):\n" + summary
             + (("\n\n" + self._preamble()) if self._preamble else "")},
        ] + self.messages[split:]
        return f"summarised {len(old)} messages"

    async def _recover_overflow(self) -> str:
        """The provider refused the request as too big (our estimate was too low). Shrink the
        conversation in stronger steps: summarise, clear tool output, then keep only the newest."""
        self._skip_compaction_until = 0
        try:
            note = await self._compact()
        except (ProviderError, StreamInterrupted, AuthRejected, Cancelled):
            note = "summary failed"
        cleared = 0
        for m in self.messages[1:max(len(self.messages) - 2, 1)]:
            if m.get("role") == "tool" and m.get("content") != CLEARED_TOOL_OUTPUT:
                m["content"] = CLEARED_TOOL_OUTPUT
                cleared += 1
        if self._context_limit and self.estimate_tokens() >= 0.9 * self._context_limit:
            # Still too big: drop the middle and keep the newest messages (never an orphan result).
            split = max(len(self.messages) - 4, 1)
            while split < len(self.messages) and self.messages[split]["role"] == "tool":
                split += 1
            if self._on_compact and split > 1:
                self._on_compact(self.messages[1:split])
            self.messages = [self.messages[0],
                             {"role": "user", "content": "(earlier conversation was dropped to fit "
                              "the model's context window; use recall_context to look things up)"}
                             ] + self.messages[split:]
            note += "; dropped older messages"
        return f"{note}; cleared {cleared} tool results"

    def _count_usage(self, usage: dict[str, int]) -> None:
        prompt = usage.get("prompt_tokens", 0)
        completion = usage.get("completion_tokens", 0)
        cached = usage.get("cached_tokens", 0)
        cost_micro = usage.get("cost_micro", 0)
        for key, amount in (("prompt", prompt), ("completion", completion),
                            ("cached", cached), ("cost_micro", cost_micro)):
            self.usage_total[key] = self.usage_total.get(key, 0) + amount
        self.last_usage = {"prompt": prompt, "completion": completion, "cached": cached}
        log.info("model call: prompt=%d completion=%d cached=%d cost=$%.6f", prompt, completion,
                 cached, cost_micro / 1_000_000)
        if self._on_usage:
            self._on_usage(prompt, completion, cached, cost_micro)

    def repair_messages(self) -> int:
        """Give every assistant tool call a result message.

        A turn that was hard-stopped (or a crash) can leave tool calls without results, which
        providers reject. Missing results are filled with a short placeholder. Returns how many.
        """
        repaired: list[dict[str, Any]] = []
        fixed = 0
        i = 0
        while i < len(self.messages):
            message = self.messages[i]
            repaired.append(message)
            i += 1
            calls = message.get("tool_calls") if message.get("role") == "assistant" else None
            if not calls:
                continue
            wanted = [c["id"] for c in calls]
            seen = set()
            while i < len(self.messages) and self.messages[i].get("role") == "tool":
                seen.add(self.messages[i].get("tool_call_id"))
                repaired.append(self.messages[i])
                i += 1
            for call_id in wanted:
                if call_id not in seen:
                    repaired.append({"role": "tool", "tool_call_id": call_id,
                                     "content": CANCELLED_TOOL_OUTPUT})
                    fixed += 1
        self.messages = repaired
        return fixed

    def add_tools(self, tools: list[ToolDef], plan_safe: Iterable[str] = ()) -> None:
        """Add tools that became available after startup (for example from MCP servers).

        plan_safe names the ones that only read, so plan mode may use them too.
        """
        for tool in tools:
            self._tools[tool.name] = tool
        self._plan_tools = self._plan_tools | frozenset(plan_safe)

    def enter_plan_mode(self) -> None:
        self.mode = "plan"
        self.pending_plan = None

    def leave_plan_mode(self) -> None:
        self.mode = "execute"
        self.pending_plan = None

    def approve_plan(self) -> str:
        """The user approved the pending plan: switch to execute mode and return the plan."""
        plan = self.pending_plan or ""
        self.leave_plan_mode()
        return plan

    def reject_plan(self) -> None:
        self.pending_plan = None  # stay in plan mode so the plan can be revised

    def _tool_specs(self) -> list[dict[str, Any]] | None:
        if self.mode == "plan":
            specs = [{"type": "function", "function": t.schema}
                     for t in self._tools.values() if t.name in self._plan_tools]
            specs.append({"type": "function", "function": PLAN_TOOL})
            return specs
        if not self._tools:
            return None
        return [{"type": "function", "function": t.schema} for t in self._tools.values()]

    # ----- one user request ------------------------------------------------

    def _new_guards(self) -> TurnGuards:
        guards = TurnGuards()
        if self._slow_seconds is not None:
            guards.slow.__init__(self._slow_seconds)  # type: ignore[misc]
        return guards

    @staticmethod
    def _parse_call(call: Any) -> tuple[Any, dict[str, Any], str | None]:
        try:
            args = json.loads(call.arguments) if call.arguments.strip() else {}
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")  # noqa: TRY004
        except ValueError as exc:
            return call, {}, f"invalid tool arguments: {exc}"
        return call, args, None

    def _can_run_in_parallel(self, name: str) -> bool:
        tool = self._tools.get(name)
        if tool is None or not tool.read_only:
            return False
        return self.mode == "execute" or name in self._plan_tools

    def _batches(self, parsed: list[tuple[Any, dict[str, Any], str | None]]
                 ) -> list[list[tuple[Any, dict[str, Any], str | None]]]:
        """Consecutive read-only calls form one parallel batch; everything else runs alone."""
        batches: list[list[tuple[Any, dict[str, Any], str | None]]] = []
        run: list[tuple[Any, dict[str, Any], str | None]] = []
        for item in parsed:
            if item[2] is None and self._can_run_in_parallel(item[0].name):
                run.append(item)
                continue
            if run:
                batches.append(run)
                run = []
            batches.append([item])
        if run:
            batches.append(run)
        return batches

    async def _timed(self, name: str, args: dict[str, Any], bad: str | None
                     ) -> tuple[bool, str, float]:
        start = time.monotonic()
        ok, out = await self._execute(name, args, bad)
        return ok, out, time.monotonic() - start

    def _budget_problem(self, step: int) -> list[AgentEvent] | None:
        if self._budget_check:
            blocked = self._budget_check()
            if blocked:
                return [{"type": "error", "message": blocked},
                        {"type": "done", "stop_reason": "budget_exhausted", "steps": step}]
        if self._token_budget is not None:
            used = self.total_tokens()
            if used >= self._token_budget:
                return [{"type": "error", "message": f"session token budget reached ({used:,} / "
                         f"{self._token_budget:,}). Use /budget reset to continue."},
                        {"type": "done", "stop_reason": "budget_exhausted", "steps": step}]
        return None

    async def run(
        self, user_text: str, cancellation: asyncio.Event | None = None
    ) -> AsyncIterator[AgentEvent]:
        self.repair_messages()
        self._cancellation = cancellation
        if self._context_hint:
            try:
                # It scans the code index; in a worker thread the interface stays responsive.
                extra = await asyncio.to_thread(self._context_hint, user_text)
            except Exception:
                log.exception("auto-context failed")
                extra = ""
            if extra:
                user_text = f"{user_text}\n\n{extra}"
        if self.mode == "plan":
            user_text = PLAN_PREFIX + user_text
        self.messages.append({"role": "user", "content": user_text})
        if self._on_turn_start:
            self._on_turn_start()
        guards = self._new_guards()
        verify_attempts = 0
        empty_retries = 0
        overflow_recoveries = 0
        step = 0
        while step < self._max_steps:
            problem = self._budget_problem(step)
            if problem:
                for event in problem:
                    yield event
                return
            if (self._token_budget is not None and not self._budget_warned
                    and self.total_tokens() >= 0.8 * self._token_budget):
                self._budget_warned = True
                yield {"type": "recovery",
                       "reason": f"80% of session token budget used ({self.total_tokens():,})"}
            if self._notices:  # finished background jobs and similar news
                for note in self._notices():
                    self.messages.append({"role": "user", "content": note})
                    yield {"type": "job_notice", "text": note}
            step += 1
            yield {"type": "step_start", "step": step}
            if self._needs_compaction():
                yield {"type": "recovery", "reason": "summarising older conversation"}
                try:
                    note = await self._compact()
                    yield {"type": "recovery", "reason": note}
                except (ProviderError, StreamInterrupted, AuthRejected, Cancelled) as exc:
                    yield {"type": "recovery", "reason": f"summary skipped: {exc}"}
            self.prune_duplicate_tool_output()
            self.shrink_old_tool_output()
            cleared = self.trim_old_tool_output()
            if cleared:
                yield {"type": "recovery", "reason": f"cleared {cleared} old tool results"}
            response = None
            specs = self._tool_specs()
            self._sent_raw = (self._estimator.raw_messages(self.messages)
                              + self._estimator.raw_tools(specs))
            try:
                async for kind, payload in self._streamer.stream(
                    self.messages, specs, max_tokens=self._max_tokens,
                    cancellation=cancellation,
                ):
                    if kind == "token":
                        yield {"type": "token", "text": payload}
                    elif kind == "reasoning":
                        yield {"type": "reasoning", "text": payload}
                    elif kind == "retry":
                        yield {"type": "retry", "reason": payload[0], "attempt": payload[1]}
                    else:
                        response = payload
            except Cancelled:
                yield {"type": "done", "stop_reason": "cancelled", "steps": step}
                return
            except AuthRejected as exc:
                yield {"type": "error", "message": f"authentication rejected: {exc}"}
                yield {"type": "done", "stop_reason": "auth_error", "steps": step}
                return
            except (ProviderError, StreamInterrupted) as exc:
                if CONTEXT_OVERFLOW.search(str(exc)) and overflow_recoveries < MAX_OVERFLOW_RECOVERIES:
                    overflow_recoveries += 1
                    log.warning("context overflow reported by provider: %s", exc)
                    yield {"type": "recovery", "reason": "the model said the request was too big; "
                           + await self._recover_overflow()}
                    continue
                log.error("model request failed: %s", exc)
                yield {"type": "error", "message": str(exc)}
                yield {"type": "done", "stop_reason": "error", "steps": step}
                return

            assert response is not None
            if response.usage:
                self._estimator.observe(self._sent_raw, response.usage.get("prompt_tokens", 0))
                self._count_usage(response.usage)
                yield {
                    "type": "usage",
                    "prompt_tokens": response.usage.get("prompt_tokens", 0),
                    "completion_tokens": response.usage.get("completion_tokens", 0),
                }
            cut_off = response.finish_reason == "length"

            if not response.tool_calls:
                if not response.text.strip() and empty_retries < MAX_EMPTY_RETRIES:
                    empty_retries += 1
                    yield {"type": "recovery", "reason": "empty completion, retrying"}
                    continue
                if cut_off and response.text.strip():
                    guards.continuation.extra = self._pending_todos() if self._pending_todos else 0
                    if guards.continuation.try_continue():
                        self.messages.append({"role": "assistant", "content": response.text})
                        self.messages.append({"role": "user", "content": CONTINUE_TEXT})
                        yield {"type": "recovery", "reason": "answer was cut off; continuing"}
                        continue
                if self._before_done and self.mode == "execute" and verify_attempts < MAX_VERIFY_RETRIES:
                    yield {"type": "status", "text": "Checking the changed files"}
                    # Syntax, lint and build checks can take minutes (go build, tsc); run them in a
                    # worker thread so the screen keeps updating and Esc still works.
                    problem_text = await asyncio.to_thread(self._before_done)
                    if problem_text:
                        verify_attempts += 1
                        self.messages.append({"role": "assistant", "content": response.text})
                        self.messages.append({"role": "user", "content": problem_text})
                        yield {
                            "type": "recovery",
                            "reason": f"checks failed; asking the agent to fix "
                            f"({verify_attempts}/{MAX_VERIFY_RETRIES})",
                        }
                        continue
                self.messages.append({"role": "assistant", "content": response.text})
                yield {"type": "done", "stop_reason": "end_turn", "steps": step}
                return

            empty_retries = 0
            parsed = [self._parse_call(c) for c in response.tool_calls]
            if cut_off and any(bad for _, _, bad in parsed) and guards.truncated.try_retry():
                # The call was cut mid-argument; do not keep it, ask for a smaller one.
                self.messages.append({"role": "user", "content": TRUNCATED_NUDGE})
                yield {"type": "recovery",
                       "reason": "a tool call was cut off by the output limit; asking for a smaller one"}
                continue
            self.messages.append(
                {
                    "role": "assistant",
                    "content": response.text or None,
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": c.arguments},
                        }
                        for c in response.tool_calls
                    ],
                }
            )
            handled: set[str] = set()
            step_calls: list[tuple[str, bool, str]] = []
            nudges: list[str] = []
            stop_message: str | None = None
            for batch in self._batches(parsed):
                if cancellation is not None and cancellation.is_set():
                    # Every tool call needs a result message, or the next request is rejected.
                    for call, _, _ in parsed:
                        if call.id not in handled:
                            self.messages.append({"role": "tool", "tool_call_id": call.id,
                                                  "content": CANCELLED_TOOL_OUTPUT})
                    yield {"type": "done", "stop_reason": "cancelled", "steps": step}
                    return
                for call, args, _ in batch:
                    yield {"type": "tool_start", "id": call.id, "name": call.name, "args": args}
                if len(batch) > 1:
                    results = await asyncio.gather(*(self._timed(c.name, a, b) for c, a, b in batch))
                else:
                    results = [await self._timed(batch[0][0].name, batch[0][1], batch[0][2])]
                for (call, _args, _bad), (ok, out, seconds) in zip(batch, results, strict=True):
                    yield {"type": "tool_output", "id": call.id, "text": out}
                    yield {"type": "tool_end", "id": call.id, "name": call.name, "ok": ok}
                    self.messages.append({"role": "tool", "tool_call_id": call.id, "content": out})
                    handled.add(call.id)
                    step_calls.append((call.name, ok, out))
                    log.info("tool %s ok=%s %.2fs output=%d chars", call.name, ok, seconds, len(out))
                    action = guards.repeat.record(call.name, call.arguments, out)
                    if action == "nudge":
                        nudges.append("You have repeated the same tool call with the same result "
                                      f"{guards.repeat.count} times. Do not repeat it. Try a "
                                      "different approach, or explain what is blocking you.")
                    elif action == "stop":
                        stop_message = (f"stuck: '{call.name}' repeated {guards.repeat.count} "
                                        "times with the same result")
                    slow = guards.slow.record(call.name, ok, seconds)
                    if slow:
                        nudges.append(slow)

            progress = guards.no_progress.end_step(step_calls)
            if progress == "nudge":
                nudges.append("Your last several tool calls failed with the same errors. Read the "
                              "error messages, change your approach, or ask the user for help.")
            elif progress == "stop":
                stop_message = stop_message or "stuck: the same tool errors kept repeating"
            for text in nudges:  # after all tool results: a user message may not come between them
                self.messages.append({"role": "user", "content": text})
            if nudges:
                log.warning("nudging the model: %s", nudges[0][:100])
                yield {"type": "recovery", "reason": "stuck or slow; nudging the model"}
            if stop_message:
                log.warning("stopping the turn: %s", stop_message)
                yield {"type": "error", "message": stop_message}
                yield {"type": "done", "stop_reason": "no_progress", "steps": step}
                return

            if self.pending_plan:
                yield {"type": "plan_ready", "plan": self.pending_plan}
                yield {"type": "done", "stop_reason": "plan_ready", "steps": step}
                return

            if cancellation is not None and cancellation.is_set():
                yield {"type": "done", "stop_reason": "cancelled", "steps": step}
                return

        yield {"type": "done", "stop_reason": "max_steps", "steps": step}

    async def _execute(self, name: str, args: dict[str, Any], bad: str | None) -> tuple[bool, str]:
        if bad:
            return False, redact(f"Error: {bad}")
        if self.mode == "plan":
            if name == "submit_plan":
                plan = str(args.get("plan", "")).strip()
                if not plan:
                    return False, "Error: the plan is empty; write the steps."
                self.pending_plan = plan
                return True, "Plan received. Waiting for the user to approve it."
            if name not in self._plan_tools:
                return False, (f"Error: {name} is not available in plan mode (read-only). "
                               "Finish with submit_plan.")
        tool = self._tools.get(name)
        if tool is None:
            return False, f"Error: unknown tool {name!r}. Available: {sorted(self._tools)}"
        try:
            if inspect.iscoroutinefunction(tool.handler):
                result = await tool.handler(args)
            else:
                # Plain functions run in a worker thread so a slow search or build cannot
                # freeze the interface or block Esc.
                result = await asyncio.to_thread(tool.handler, args)
                if inspect.isawaitable(result):
                    result = await result
        except Exception as exc:  # noqa: BLE001 - tool failures go back to the model
            return False, redact(f"Error: {type(exc).__name__}: {exc}")
        text = redact(str(result))
        if tool.untrusted:
            text = fence(name, text)
        return True, text
