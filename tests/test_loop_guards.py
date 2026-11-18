import asyncio
import time

import pytest
from fakes import FakeAdapter, text, tool_call

from pcoder.agent.guards import (
    ContinuationController,
    NoProgressGuard,
    RepeatGuard,
    SlowProgressGuard,
    TruncatedCallGuard,
)
from pcoder.agent.loop import CONTINUE_TEXT, TRUNCATED_NUDGE, AgentLoop, ToolDef
from pcoder.agent.streaming import LLMStreamer
from pcoder.provider.adapter import LLMChunk, ToolCallDelta
from pcoder.tools.process import MAX_STREAM_CHARS
from pcoder.tools.registry import build_tools
from pcoder.tools.workspace import Workspace

SCHEMA = {"name": "t", "description": "d", "parameters": {"type": "object", "properties": {}}}


def tool(name, handler, **kw):
    return ToolDef(name, {**SCHEMA, "name": name}, handler, **kw)


def loop_with(script, tools=None, **kw):
    return AgentLoop(LLMStreamer(FakeAdapter(script), base_delay=0), tools, **kw)


async def run(loop, prompt="go", **kw):
    return [e async for e in loop.run(prompt, **kw)]


def cut_off_text(s):
    return [LLMChunk(text=s), LLMChunk(finish_reason="length")]


# ---------- guard state machines ----------

def test_repeat_guard_nudges_then_stops():
    g = RepeatGuard()
    results = [g.record("t", "{}", "same") for _ in range(5)]
    assert results == [None, None, "nudge", None, "stop"]
    assert g.record("t", "{}", "different") is None  # a different result resets the count


def test_no_progress_guard_needs_repeated_failures_only():
    g = NoProgressGuard()
    fail = [("read_file", False, "Error: not found: x.py")]
    assert [g.end_step(fail) for _ in range(5)] == [None, None, "nudge", None, "stop"]
    assert g.end_step([("read_file", True, "ok")]) is None  # any success resets it
    assert g.end_step(fail) is None


def test_no_progress_guard_ignores_different_errors():
    g = NoProgressGuard()
    for i in range(10):
        assert g.end_step([("read_file", False, f"Error: different {i}")]) is None


def test_slow_progress_guard_counts_only_time_without_code_changes():
    g = SlowProgressGuard(limit_seconds=10)
    assert g.record("run_tests", True, 6) is None
    assert g.record("write_file", True, 1) is None  # a code change resets the clock
    assert g.record("run_tests", True, 6) is None
    nudge = g.record("run_tests", True, 6)
    assert nudge and "without changing any code" in nudge
    assert g.record("run_tests", True, 11) and g.record("run_tests", True, 11) is None  # max 2


def test_continuation_and_truncation_budgets():
    c = ContinuationController()
    assert [c.try_continue() for _ in range(4)] == [True, True, True, False]
    c = ContinuationController(extra=20)  # many pending todos raise the allowance, up to 10
    assert sum(c.try_continue() for _ in range(15)) == 10
    t = TruncatedCallGuard()
    assert [t.try_retry(), t.try_retry()] == [True, False]


# ---------- the loop uses them ----------

async def test_answer_cut_off_by_the_limit_is_continued():
    loop = loop_with([cut_off_text("part one, "), text("part two")])
    events = await run(loop)
    assert any(e["type"] == "recovery" and "continuing" in e["reason"] for e in events)
    contents = [m["content"] for m in loop.messages if m["role"] != "system"]
    assert contents[1:] == ["part one, ", CONTINUE_TEXT, "part two"]
    assert events[-1]["stop_reason"] == "end_turn"


async def test_continuations_are_bounded():
    loop = loop_with([cut_off_text("x")])  # the model is always cut off
    events = await run(loop)
    assert sum(1 for e in events if e["type"] == "recovery" and "continuing" in e["reason"]) == 3
    assert events[-1]["stop_reason"] == "end_turn"


async def test_pending_todos_raise_the_continuation_allowance():
    loop = loop_with([cut_off_text("x")], pending_todos=lambda: 4)
    events = await run(loop)
    assert sum(1 for e in events if e["type"] == "recovery" and "continuing" in e["reason"]) == 7


def cut_off_call():
    return [LLMChunk(tool_calls=[ToolCallDelta(0, "c1", "t", '{"path": "a')]),
            LLMChunk(finish_reason="length")]


async def test_cut_off_tool_call_is_not_run_and_gets_one_retry():
    ran = []
    loop = loop_with([cut_off_call(), text("fine")], [tool("t", lambda a: ran.append(a) or "ok")])
    events = await run(loop)
    assert ran == []
    assert any("cut off" in e.get("reason", "") for e in events if e["type"] == "recovery")
    assert TRUNCATED_NUDGE in [m["content"] for m in loop.messages]
    assert not any(m.get("tool_calls") for m in loop.messages)  # the broken call was discarded
    assert events[-1]["stop_reason"] == "end_turn"


async def test_a_second_cut_off_call_falls_back_to_an_error_for_the_model():
    loop = loop_with([cut_off_call(), cut_off_call(), text("fine")], [tool("t", lambda a: "ok")])
    events = await run(loop)
    outputs = [e["text"] for e in events if e["type"] == "tool_output"]
    assert outputs and "invalid tool arguments" in outputs[0]


async def test_repeated_errors_with_varying_arguments_stop_the_turn():
    def boom(args):
        raise RuntimeError("same failure")

    script = [tool_call("t", f'{{"n": {i}}}', call_id=f"c{i}") for i in range(12)]
    loop = loop_with(script, [tool("t", boom)], max_steps=30)
    events = await run(loop)
    assert events[-1]["stop_reason"] == "no_progress"
    assert any(e["type"] == "recovery" and "nudging" in e["reason"] for e in events)
    assert sum(1 for e in events if e["type"] == "step_start") == 5


async def test_nudges_come_after_all_tool_results_of_the_step():
    chunks = [LLMChunk(tool_calls=[ToolCallDelta(i, f"c{i}", "t", "{}") for i in range(3)]),
              LLMChunk(finish_reason="tool_calls")]
    loop = loop_with([chunks, text("done")], [tool("t", lambda a: "same")])
    await run(loop)
    roles = [m["role"] for m in loop.messages[2:]]
    assert roles[:5] == ["assistant", "tool", "tool", "tool", "user"]  # nudge after the 3rd result


async def test_slow_tools_without_code_changes_trigger_a_nudge():
    loop = loop_with([tool_call("t", "{}"), text("done")], [tool("t", lambda a: time.sleep(0.2) or "x")],
                     slow_progress_seconds=0.1)
    events = await run(loop)
    assert any(e["type"] == "recovery" and "nudging" in e["reason"] for e in events)
    assert any("without changing any code" in str(m["content"]) for m in loop.messages)


# ---------- parallel and non-blocking tools ----------

def two_calls(a="t", b="t"):
    return [LLMChunk(tool_calls=[ToolCallDelta(0, "c0", a, "{}"), ToolCallDelta(1, "c1", b, "{}")]),
            LLMChunk(finish_reason="tool_calls")]


async def test_consecutive_read_only_calls_run_in_parallel():
    slow = lambda a: time.sleep(0.4) or "done"
    loop = loop_with([two_calls(), text("ok")], [tool("t", slow, read_only=True)])
    start = time.monotonic()
    events = await run(loop)
    assert time.monotonic() - start < 0.75  # two 0.4 s calls overlapped
    assert [e["type"] for e in events].count("tool_end") == 2


async def test_calls_that_change_things_run_one_after_another():
    slow = lambda a: time.sleep(0.3) or "done"
    loop = loop_with([two_calls(), text("ok")], [tool("t", slow, read_only=False)])
    start = time.monotonic()
    await run(loop)
    assert time.monotonic() - start >= 0.6


async def test_results_stay_in_call_order_even_when_run_in_parallel():
    def slow_then_fast(args):
        return "first"

    loop = loop_with([two_calls("a", "b"), text("ok")],
                     [tool("a", lambda a: time.sleep(0.3) or "A", read_only=True),
                      tool("b", lambda a: "B", read_only=True)])
    await run(loop)
    results = [m for m in loop.messages if m["role"] == "tool"]
    assert [(m["tool_call_id"], m["content"]) for m in results] == [("c0", "A"), ("c1", "B")]


async def test_a_slow_synchronous_tool_does_not_freeze_the_event_loop():
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.05)
            ticks += 1

    task = asyncio.create_task(ticker())
    loop = loop_with([tool_call("t", "{}"), text("ok")], [tool("t", lambda a: time.sleep(0.5) or "x")])
    await run(loop)
    task.cancel()
    assert ticks >= 5  # the UI's timers kept running while the tool slept


async def test_cancelling_between_batches_stubs_the_unrun_calls():
    cancel = asyncio.Event()
    loop = loop_with([two_calls("a", "b")],
                     [tool("a", lambda a: cancel.set() or "A"), tool("b", lambda a: "B")])
    events = await run(loop, cancellation=cancel)
    assert events[-1]["stop_reason"] == "cancelled"
    results = {m["tool_call_id"]: m["content"] for m in loop.messages if m["role"] == "tool"}
    assert results["c0"] == "A" and "cancelled" in results["c1"]


# ---------- notices and preamble ----------

async def test_notices_are_added_before_the_next_request():
    pending = ["[job j1 finished: exit 0]"]
    loop = loop_with([text("ok")], notices=lambda: [pending.pop()] if pending else [])
    events = await run(loop)
    assert any(e["type"] == "job_notice" and "j1" in e["text"] for e in events)
    assert any(m["content"] == "[job j1 finished: exit 0]" for m in loop.messages)


async def test_compaction_summary_carries_the_preamble():
    adapter = FakeAdapter([text("## Goal\nfix it")])
    loop = AgentLoop(LLMStreamer(adapter, base_delay=0), context_limit=200,
                     preamble=lambda: "Open todos: [ ] write tests")
    for i in range(12):
        loop.messages.append({"role": "user", "content": f"old {i} " * 10})
        loop.messages.append({"role": "assistant", "content": f"reply {i} " * 10})
    await loop._compact()
    assert "fix it" in loop.messages[1]["content"]
    assert "Open todos: [ ] write tests" in loop.messages[1]["content"]


# ---------- shell guards ----------

async def test_long_foreground_waits_are_refused_and_short_ones_allowed(tmp_path):
    async def approve(c, t, r):
        return True

    run_shell = next(t for t in build_tools(Workspace(tmp_path), approve) if t.name == "run_shell")
    for cmd in ("sleep 60", "echo hi && sleep 120", "timeout /t 90"):
        assert "run_background" in await run_shell.handler({"command": cmd})
    assert "refused" not in await run_shell.handler({"command": "echo quick"})


def test_stream_capture_cap_is_200_kb():
    assert MAX_STREAM_CHARS == 200_000


@pytest.mark.parametrize("name", ["read_file", "search_content", "git_diff", "web_fetch"])
def test_read_only_tools_are_marked_parallel_safe(tmp_path, name):
    tools = {t.name: t for t in build_tools(Workspace(tmp_path), lambda c, t, r: None)}
    assert tools[name].read_only
    assert not tools["write_file"].read_only and not tools["run_shell"].read_only


# ---------- provider says the request was too big ----------

def fat_history(loop, n=14):
    for i in range(n):
        loop.messages.append({"role": "user", "content": f"old question {i} " * 20})
        loop.messages.append({"role": "assistant", "content": f"old answer {i} " * 20})


async def test_context_overflow_from_the_provider_shrinks_and_retries_without_backoff():
    from pcoder.provider.adapter import ProviderError
    overflow = ProviderError("This model's maximum context length is 32000 tokens, you sent 41000")
    adapter = FakeAdapter([[overflow], text("## Goal\nsummary of work"), text("all done")])
    loop = AgentLoop(LLMStreamer(adapter, base_delay=0), context_limit=10**9)
    fat_history(loop)
    events = await run(loop)
    kinds = [e["type"] for e in events]
    assert "retry" not in kinds  # retrying an oversized request cannot help
    assert any(e["type"] == "recovery" and "too big" in e["reason"] for e in events)
    assert events[-1] == {"type": "done", "stop_reason": "end_turn", "steps": events[-1]["steps"]}
    assert adapter.calls == 3
    assert "summary of work" in loop.messages[1]["content"]


async def test_context_overflow_that_never_clears_ends_with_an_error():
    from pcoder.provider.adapter import ProviderError
    overflow = ProviderError("context_length_exceeded")
    adapter = FakeAdapter([[overflow]])  # every call overflows, including summaries
    loop = AgentLoop(LLMStreamer(adapter, base_delay=0), context_limit=10**9)
    fat_history(loop)
    events = await run(loop)
    assert events[-1]["stop_reason"] == "error"
    assert sum(1 for e in events if e["type"] == "recovery" and "too big" in e["reason"]) == 2


async def test_overflow_recovery_clears_old_tool_results_and_keeps_pairing_valid():
    from pcoder.provider.adapter import ProviderError
    overflow = ProviderError("prompt is too long")
    adapter = FakeAdapter([[overflow], [overflow], text("")])
    loop = AgentLoop(LLMStreamer(adapter, base_delay=0), context_limit=400)
    for i in range(8):
        loop.messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": "t", "arguments": "{}"}}]})
        loop.messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": "x" * 3000})
    note = await loop._recover_overflow()
    assert "dropped older messages" in note
    roles = [m["role"] for m in loop.messages]
    assert roles[0] == "system" and roles[1] == "user"
    assert roles[2] != "tool"  # never starts with a result whose call was removed
