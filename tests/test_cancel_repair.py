import asyncio
import sys
import time

from fakes import FakeAdapter, text

from pcoder.agent.loop import CANCELLED_TOOL_OUTPUT, AgentLoop, ToolDef
from pcoder.agent.streaming import LLMStreamer
from pcoder.provider.adapter import LLMChunk, ToolCallDelta
from pcoder.tools import process
from pcoder.tools.process import run_command


def test_cancel_flag_stops_a_running_command_quickly(tmp_path):
    process.CANCEL.clear()
    import threading

    threading.Timer(0.6, process.CANCEL.set).start()
    start = time.time()
    try:
        res = run_command([sys.executable, "-c", "import time; time.sleep(60)"], str(tmp_path), 120)
    finally:
        process.CANCEL.clear()
    assert res.cancelled and res.returncode is None and not res.timed_out
    assert time.time() - start < 15


def test_repair_messages_fills_missing_tool_results():
    loop = AgentLoop(LLMStreamer(FakeAdapter([text("x")])))
    loop.messages += [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "t", "arguments": "{}"}},
            {"id": "b", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "result a"},
    ]
    assert loop.repair_messages() == 1
    assert loop.messages[-1] == {"role": "tool", "tool_call_id": "b",
                                 "content": CANCELLED_TOOL_OUTPUT}
    assert loop.repair_messages() == 0  # idempotent


async def test_cancel_between_tool_calls_stubs_the_rest_and_stops():
    cancel = asyncio.Event()

    def first(args):
        cancel.set()  # the user pressed Esc while the first tool ran
        return "one"

    schema = {"name": "t", "description": "d", "parameters": {"type": "object", "properties": {}}}
    tool = ToolDef("t", schema, first)
    two_calls = [
        LLMChunk(tool_calls=[ToolCallDelta(0, "c1", "t", "{}"), ToolCallDelta(1, "c2", "t", "{}")]),
        LLMChunk(finish_reason="tool_calls"),
    ]
    loop = AgentLoop(LLMStreamer(FakeAdapter([two_calls, text("never")])), [tool])
    events = [e async for e in loop.run("go", cancellation=cancel)]
    assert events[-1]["stop_reason"] == "cancelled"
    results = {m["tool_call_id"]: m["content"] for m in loop.messages if m["role"] == "tool"}
    assert results["c1"] == "one"
    assert results["c2"] == CANCELLED_TOOL_OUTPUT


def test_clipboard_round_trip_has_no_hidden_characters():
    from pcoder.clipboard import read_clipboard, write_clipboard

    sample = "round trip: line one\nline two — ünïcode ✓"
    if not write_clipboard(sample):
        import pytest

        pytest.skip("no clipboard tool available on this machine")
    assert read_clipboard() == sample  # no byte-order mark, no stray characters
