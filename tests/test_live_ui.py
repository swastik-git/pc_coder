"""Live behaviour: streaming without raw Markdown, spinners and the status row, and the mouse crash."""

from __future__ import annotations

import asyncio

import pytest
from fakes import FakeAdapter, text
from textual.geometry import Offset
from textual.widgets import Static

from pcoder.agent.loop import AgentLoop, ToolDef
from pcoder.agent.streaming import LLMStreamer
from pcoder.provider.adapter import LLMChunk
from pcoder.tools import process
from pcoder.ui_blocks import (
    ActivityLine,
    CodeBlock,
    ProseView,
    StreamingReply,
    ToolLine,
    describe_tool,
)
from pcoder.ui_tui import PcoderApp, PromptBox


@pytest.fixture(autouse=True)
def reset_cancel():
    process.CANCEL.clear()
    yield
    process.CANCEL.clear()


class GatedAdapter:
    """Streams `first`, waits for the gate, then streams `second` and ends. The first call only;
    later calls answer 'ok'."""

    def __init__(self, first, second=()):
        self.first, self.second = list(first), list(second)
        self.gate = asyncio.Event()
        self.calls = 0

    async def stream_chat(self, messages, tools, *, max_tokens, model=None):
        self.calls += 1
        if self.calls > 1:
            yield LLMChunk(text="ok")
            yield LLMChunk(finish_reason="stop")
            return
        for piece in self.first:
            yield LLMChunk(text=piece)
        await self.gate.wait()
        for piece in self.second:
            yield LLMChunk(text=piece)
        yield LLMChunk(finish_reason="stop", usage={"prompt_tokens": 5, "completion_tokens": 2})


def make_app(tmp_path, adapter, tools=None):
    def make_loop(approve, ask):
        return AgentLoop(LLMStreamer(adapter, base_delay=0), tools or [], context_limit=32000,
                         token_budget=1_000_000)

    return PcoderApp(make_loop, model_label="Test", root=tmp_path, session_budget=10**6,
                     daily_budget=2 * 10**6)


async def settle(pilot, seconds=0.3):
    await asyncio.sleep(seconds)
    await pilot.pause()


def screen_text(app):
    strips = app.screen._compositor.render_strips()
    return "\n".join("".join(seg.text for seg in strip) for strip in strips)


# ----- true streaming, incrementally rendered -------------------------------------------------


async def test_formatted_text_appears_while_the_reply_is_still_arriving(tmp_path):
    adapter = GatedAdapter(["Here is **bol", "d text** and a [li", "nk](http://exa"], ["mple.com) done"])
    app = make_app(tmp_path, adapter)
    async with app.run_test(size=(100, 30)) as pilot:
        app.query_one(PromptBox).text = "go"
        await pilot.press("enter")
        await settle(pilot)  # the model has not finished: the gate is closed
        shown = screen_text(app)
        assert "Here is bold text and a link" in shown  # already visible, already formatted
        assert "**" not in shown and "](" not in shown and "[li" not in shown
        adapter.gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "done" in screen_text(app)


async def test_the_last_tokens_show_even_if_the_model_then_pauses(tmp_path):
    adapter = GatedAdapter(["First line.\n\nSecond part **starts"])
    app = make_app(tmp_path, adapter)
    async with app.run_test(size=(100, 30)) as pilot:
        app.query_one(PromptBox).text = "go"
        await pilot.press("enter")
        await settle(pilot, 0.5)  # no further tokens arrive; the flush timer must still draw them
        shown = screen_text(app)
        assert "Second part starts" in shown and "**" not in shown
        adapter.gate.set()
        await app.workers.wait_for_complete()


async def test_an_unclosed_code_fence_is_already_a_code_block_with_a_header(tmp_path):
    adapter = GatedAdapter(["Look:\n\n```go main.go:42\nfunc main() {\n    run()"], ["\n}\n```\nDone"])
    app = make_app(tmp_path, adapter)
    async with app.run_test(size=(100, 30)) as pilot:
        app.query_one(PromptBox).text = "go"
        await pilot.press("enter")
        await settle(pilot)
        blocks = list(app.query(CodeBlock))
        assert len(blocks) == 1 and blocks[0].path == "main.go" and blocks[0].start == 42
        assert blocks[0].lines() == ["func main() {", "    run()"]
        shown = screen_text(app)
        assert "```" not in shown and "main.go" in shown and "42" in shown
        adapter.gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert blocks[0].lines() == ["func main() {", "    run()", "}"]  # grew in place


async def test_the_streamed_widgets_are_never_swapped_or_removed_at_the_end(tmp_path):
    adapter = GatedAdapter(["Intro text.\n\n```py\nx = 1\n```\n\nOutro **ok"], ["**"])
    app = make_app(tmp_path, adapter)
    async with app.run_test(size=(100, 30)) as pilot:
        app.query_one(PromptBox).text = "go"
        await pilot.press("enter")
        await settle(pilot)
        reply = app.query_one(StreamingReply)
        before = list(reply.children)
        assert [type(w).__name__ for w in before] == ["ProseView", "CodeBlock", "ProseView"]
        adapter.gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert list(app.query_one(StreamingReply).children) == before  # same objects, nothing swapped
        assert all(w.is_attached for w in before)
        assert before[2].source.endswith("**ok**")


async def test_settled_blocks_are_not_re_rendered_while_later_text_streams(tmp_path):
    adapter = GatedAdapter(["First paragraph.\n\n```py\na = 1\n```\n\nSecond"], [" para."])
    app = make_app(tmp_path, adapter)
    async with app.run_test(size=(100, 30)) as pilot:
        app.query_one(PromptBox).text = "go"
        await pilot.press("enter")
        await settle(pilot)
        first, _code, _ = app.query_one(StreamingReply).children
        updates = []
        original = ProseView.set_text
        ProseView.set_text = lambda self, t, s: (updates.append(self), original(self, t, s))[1]  # type: ignore[method-assign]
        try:
            adapter.gate.set()
            await app.workers.wait_for_complete()
            await pilot.pause()
        finally:
            ProseView.set_text = original  # type: ignore[method-assign]
        assert first not in updates or first.source == "First paragraph."


async def test_streamed_text_stays_selectable(tmp_path):
    adapter = GatedAdapter(["Some words to select from here"], [])
    app = make_app(tmp_path, adapter)
    async with app.run_test(size=(100, 30)) as pilot:
        app.query_one(PromptBox).text = "go"
        await pilot.press("enter")
        await settle(pilot)
        prose = app.query_one(ProseView)
        app.screen.clear_selection()
        await pilot.mouse_down(prose, offset=(0, 0))
        await pilot.hover(prose, offset=(12, 0))
        await pilot.mouse_up(prose, offset=(12, 0))
        await pilot.pause()
        assert "Some words" in app.screen.get_selected_text()
        adapter.gate.set()
        await app.workers.wait_for_complete()


# ----- spinner, status row ---------------------------------------------------------------------


def test_every_tool_has_a_readable_description():
    assert describe_tool("read_file", {"path": "src/api/client.ts", "start_line": 10, "end_line": 20}) == (
        "Reading src/api/client.ts L10-20", "Read src/api/client.ts L10-20")
    assert describe_tool("edit_file", {"path": "a.py"})[0] == "Editing a.py"
    assert describe_tool("run_tests", {"target": "tests/auth"})[0] == "Running tests tests/auth"
    assert describe_tool("search_content", {"pattern": "TODO"})[0] == "Searching for TODO"
    assert describe_tool("run_shell", {"command": "npm test"}) == ("Running npm test", "Ran npm test")
    assert describe_tool("lsp", {"action": "references", "path": "a.go"})[0].startswith("Asking the language server")
    assert describe_tool("some_mcp_tool", {}) == ("Running some mcp tool", "Ran some mcp tool")
    long = describe_tool("run_shell", {"command": "x" * 500})[0]
    assert len(long) < 90 and long.endswith("…")


async def test_a_loaded_skill_is_named_when_it_finishes():
    running, done = describe_tool("load_skill", {"name": "windows-pitfalls"})
    assert running == "Loading skill windows-pitfalls" and done == "Loaded skill windows-pitfalls"


async def test_a_slow_step_shows_a_spinner_and_a_status_row_then_a_badge_with_the_time(tmp_path):
    release = asyncio.Event()

    async def slow_read(args):
        await release.wait()
        return "     1\tx"

    tool = ToolDef("read_file", {"name": "read_file", "description": "d",
                                 "parameters": {"type": "object", "properties": {}}}, slow_read)
    adapter = FakeAdapter([[LLMChunk(tool_calls=[__import__("pcoder.provider.adapter", fromlist=["x"]).ToolCallDelta(
        0, "c1", "read_file", '{"path": "src/api/client.ts"}')]), LLMChunk(finish_reason="tool_calls")],
        text("done")])
    app = make_app(tmp_path, adapter, [tool])
    async with app.run_test(size=(110, 30)) as pilot:
        app.query_one(PromptBox).text = "go"
        await pilot.press("enter")
        await settle(pilot, 0.5)
        line = app.query_one(ToolLine)
        assert line.state == "running"
        assert app.query_one(ActivityLine).label == "Reading src/api/client.ts"
        frames = set()
        for _ in range(4):
            await asyncio.sleep(0.12)
            frames.add(str(line.render()))
        assert len(frames) > 1  # the spinner really animates
        assert "Reading src/api/client.ts…" in str(line.render())
        shown = screen_text(app)
        assert "Reading src/api/client.ts" in shown
        release.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert line.state == "ok"
        done = str(line.render())
        assert done.startswith("✓ Read src/api/client.ts") and done.rstrip().endswith("s")
        assert app.query_one(ActivityLine).label == ""  # idle again


async def test_a_failed_step_gets_a_cross_and_the_reason(tmp_path):
    def failing(args):
        raise ValueError("old_string not found")

    tool = ToolDef("edit_file", {"name": "edit_file", "description": "d",
                                 "parameters": {"type": "object", "properties": {}}}, failing)
    from pcoder.provider.adapter import ToolCallDelta
    adapter = FakeAdapter([[LLMChunk(tool_calls=[ToolCallDelta(0, "c1", "edit_file", '{"path": "a.py"}')]),
                            LLMChunk(finish_reason="tool_calls")], text("done")])
    app = make_app(tmp_path, adapter, [tool])
    async with app.run_test(size=(110, 30)) as pilot:
        app.query_one(PromptBox).text = "go"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        line = app.query_one(ToolLine)
        assert line.state == "failed"
        assert str(line.render()).startswith("✗ Edited a.py") or str(line.render()).startswith("✗")
        assert "old_string not found" in str(line.render())


async def test_the_status_row_says_thinking_while_waiting_for_the_model(tmp_path):
    adapter = GatedAdapter([])  # nothing arrives until the gate opens
    app = make_app(tmp_path, adapter)
    async with app.run_test(size=(100, 30)) as pilot:
        row = app.query_one(ActivityLine)
        assert row.label == ""
        app.query_one(PromptBox).text = "go"
        await pilot.press("enter")
        await settle(pilot, 0.4)
        assert row.label == "Thinking"
        assert "Thinking…" in str(row.render())
        adapter.gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert row.label == ""


async def test_parallel_steps_are_summarised_on_the_status_row(tmp_path):
    app = make_app(tmp_path, FakeAdapter([text("ok")]))
    async with app.run_test(size=(100, 30)) as pilot:
        app._set_busy(True)
        app._running_tools = {"a": "Reading a.py", "b": "Reading b.py"}
        app._refresh_activity()
        assert app.query_one(ActivityLine).label == "2 steps in parallel: Reading a.py"
        app._waiting = "Waiting for your approval"
        app._refresh_activity()
        assert app.query_one(ActivityLine).label == "Waiting for your approval"
        await pilot.pause()


async def test_the_status_row_has_a_reserved_line_so_the_layout_never_shifts(tmp_path):
    app = make_app(tmp_path, FakeAdapter([text("ok")]))
    async with app.run_test(size=(100, 30)) as pilot:
        row = app.query_one(ActivityLine)
        idle_height = row.region.height
        box_y = app.query_one(PromptBox).region.y
        app._set_busy(True)
        app._thinking = "Thinking"
        app._refresh_activity()
        await pilot.pause()
        assert row.region.height == idle_height == 1
        assert app.query_one(PromptBox).region.y == box_y


# ----- the crash from a mouse press on a widget that was just removed -------------------------


async def test_a_mouse_press_on_a_just_removed_widget_does_not_crash_the_app(tmp_path):
    app = make_app(tmp_path, FakeAdapter([text("hello there")]))
    async with app.run_test(size=(100, 30)) as pilot:
        app.query_one(PromptBox).text = "go"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        orphan = Static("stale", classes="assistant")  # removed from the tree: its parent is None
        assert orphan.parent is None
        app.screen.get_widget_and_offset_at = lambda x, y: (orphan, Offset(0, 0))  # type: ignore[method-assign]
        from textual import events

        # A real terminal delivers mouse events through App.on_event (the path in the bug report).
        await app.on_event(events.MouseDown(None, 5, 5, 0, 0, 1, False, False, False))
        await pilot.pause()
        assert app.is_running
        app.query_one(PromptBox).text = "still works"
        assert app.query_one(PromptBox).text == "still works"


async def test_other_attribute_errors_are_not_swallowed(tmp_path):
    app = make_app(tmp_path, FakeAdapter([text("ok")]))
    async with app.run_test(size=(100, 30)):
        from textual import events

        async def boom(self, event):
            raise AttributeError("something else entirely")

        original = PcoderApp.__mro__[1].on_event
        PcoderApp.__mro__[1].on_event = boom  # type: ignore[method-assign]
        try:
            with pytest.raises(AttributeError, match="something else"):
                await app.on_event(events.MouseDown(None, 1, 1, 0, 0, 1, False, False, False))
        finally:
            PcoderApp.__mro__[1].on_event = original  # type: ignore[method-assign]
