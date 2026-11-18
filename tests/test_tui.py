import asyncio

import pytest
from fakes import FakeAdapter, text, tool_call

from pcoder import ui_tui
from pcoder.agent.loop import AgentLoop, ToolDef
from pcoder.agent.streaming import LLMStreamer
from pcoder.provider.adapter import LLMChunk
from pcoder.tools import process
from pcoder.tools.registry import build_tools
from pcoder.tools.workspace import Workspace
from pcoder.ui_tui import ApprovalScreen, PcoderApp, PromptBox


@pytest.fixture(autouse=True)
def no_session_writes(monkeypatch):
    process.CANCEL.clear()
    yield
    process.CANCEL.clear()


def make_app(tmp_path, script, tools_factory=None, **kw):
    def make_loop(approve, ask):
        tools = tools_factory(approve, ask) if tools_factory else []
        return AgentLoop(LLMStreamer(FakeAdapter(script), base_delay=0), tools,
                         context_limit=32000, token_budget=1_000_000)

    return PcoderApp(make_loop, model_label="Test Model", root=tmp_path,
                     session_budget=1_000_000, daily_budget=2_000_000, **kw)


async def send(app, pilot, message):
    app.query_one(PromptBox).text = message
    await pilot.press("enter")
    await app.workers.wait_for_complete()
    await pilot.pause()


async def test_plain_answer_is_shown_and_prompt_cleared(tmp_path):
    app = make_app(tmp_path, [text("Hello from the model")])
    async with app.run_test(size=(110, 40)) as pilot:
        await send(app, pilot, "hi there")
        assert "> hi there" in app.plain_log
        assert any("Hello from the model" in line for line in app.plain_log)
        assert app.query_one(PromptBox).text == ""
        assert "ready" in app.status_text() and "Test Model" in app.status_text()


async def test_tool_calls_are_shown_with_result(tmp_path):
    echo = ToolDef("echo", {"name": "echo", "description": "e",
                            "parameters": {"type": "object", "properties": {}}}, lambda a: "x")
    app = make_app(tmp_path, [tool_call("echo", '{"v": 1}'), text("done")],
                   lambda approve, ask: [echo])
    async with app.run_test(size=(110, 40)) as pilot:
        await send(app, pilot, "use the tool")
        assert any(line.startswith("> echo") for line in app.plain_log)
        assert any("done" in line for line in app.plain_log)


async def test_ctrl_j_adds_a_newline_and_enter_sends(tmp_path):
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(110, 40)) as pilot:
        box = app.query_one(PromptBox)
        box.text = "line one"
        box.move_cursor((0, 8))
        await pilot.press("ctrl+j")
        await pilot.press("l", "i", "n", "e", "space", "t", "w", "o")
        assert box.text == "line one\nline two"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        assert "> line one\nline two" in app.plain_log


async def test_slash_commands(tmp_path):
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(110, 40)) as pilot:
        await send(app, pilot, "/status")
        assert any("ctx ~" in line for line in app.plain_log)
        await send(app, pilot, "/budget")
        assert any("of 1,000,000 tokens" in line for line in app.plain_log)
        await send(app, pilot, "/nonsense")
        assert any("unknown command" in line for line in app.plain_log)
        await send(app, pilot, "/clear")
        assert app.plain_log == []


async def test_reset_clears_conversation(tmp_path):
    app = make_app(tmp_path, [text("first answer")])
    async with app.run_test(size=(110, 40)) as pilot:
        await send(app, pilot, "hello")
        assert len(app.loop.messages) > 1
        await send(app, pilot, "/reset")
        assert len(app.loop.messages) == 1  # only the system prompt remains


async def test_shell_approval_dialog_allow_and_deny(tmp_path):
    ws = Workspace(tmp_path)
    command = "echo rm 42"  # contains rm, so it is dangerous and the dialog must appear
    script = [tool_call("run_shell", '{"command": "' + command.replace('"', '\\"') + '"}'),
              text("finished")]
    app = make_app(tmp_path, script, lambda approve, ask: build_tools(ws, approve, ask))
    async with app.run_test(size=(110, 40)) as pilot:
        app.query_one(PromptBox).text = "run it"
        await pilot.press("enter")
        for _ in range(100):
            if isinstance(app.screen, ApprovalScreen):
                break
            await pilot.pause(0.05)
        assert isinstance(app.screen, ApprovalScreen)
        await pilot.press("y")
        await app.workers.wait_for_complete()
        out = next(m["content"] for m in app.loop.messages if m["role"] == "tool")
        assert "42" in out

    ws2 = Workspace(tmp_path)
    app2 = make_app(tmp_path, script, lambda approve, ask: build_tools(ws2, approve, ask))
    async with app2.run_test(size=(110, 40)) as pilot:
        app2.query_one(PromptBox).text = "run it"
        await pilot.press("enter")
        for _ in range(100):
            if isinstance(app2.screen, ApprovalScreen):
                break
            await pilot.pause(0.05)
        await pilot.press("n")
        await app2.workers.wait_for_complete()
        out = next(m["content"] for m in app2.loop.messages if m["role"] == "tool")
        assert "denied" in out


async def test_ask_user_dialog_returns_the_answer(tmp_path):
    ws = Workspace(tmp_path)
    script = [tool_call("ask_user", '{"question": "Which one?", "options": ["red", "blue"]}'),
              text("thanks")]
    app = make_app(tmp_path, script, lambda approve, ask: build_tools(ws, approve, ask))
    async with app.run_test(size=(110, 40)) as pilot:
        app.query_one(PromptBox).text = "pick"
        await pilot.press("enter")
        for _ in range(100):
            if type(app.screen).__name__ == "AskScreen":
                break
            await pilot.pause(0.05)
        await pilot.click("#option-1")
        await app.workers.wait_for_complete()
        out = next(m["content"] for m in app.loop.messages if m["role"] == "tool")
        assert out == "blue"


class SlowAdapter:
    """Streams one token, then waits forever (until cancelled)."""

    async def stream_chat(self, messages, tools, *, max_tokens):
        yield LLMChunk(text="partial answer")
        await asyncio.sleep(60)
        yield LLMChunk(finish_reason="stop")


async def test_escape_stops_a_streaming_request_cleanly(tmp_path):
    def make_loop(approve, ask):
        return AgentLoop(LLMStreamer(SlowAdapter()), [])

    app = PcoderApp(make_loop, model_label="M", root=tmp_path, session_budget=1, daily_budget=1)
    async with app.run_test(size=(110, 40)) as pilot:
        app.query_one(PromptBox).text = "go"
        await pilot.press("enter")
        for _ in range(100):
            if any("partial" in (app._reply_buf or "") for _ in [0]):
                break
            await pilot.pause(0.05)
        await pilot.press("escape")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=10)
        await pilot.pause()
        assert not app._busy
        assert "stopped" in app.plain_log
        assert "ready" in app.status_text()


async def test_ctrl_c_stops_a_running_command_and_keeps_messages_valid(tmp_path):
    ws = Workspace(tmp_path)
    slow = 'python -c "import time; time.sleep(60)"'  # not dangerous: runs without asking
    script = [tool_call("run_shell", '{"command": "' + slow.replace('"', '\\"') + '"}'),
              text("never reached")]
    app = make_app(tmp_path, script, lambda approve, ask: build_tools(ws, approve, ask))
    async with app.run_test(size=(110, 40)) as pilot:
        app.query_one(PromptBox).text = "sleep"
        await pilot.press("enter")
        await pilot.pause(1.5)  # the command is now running
        await pilot.press("ctrl+c")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=15)
        tool_msgs = [m for m in app.loop.messages if m["role"] == "tool"]
        assert tool_msgs and "cancelled" in tool_msgs[0]["content"]
        assert not app._busy


async def test_ctrl_c_twice_when_idle_exits(tmp_path):
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(110, 40)) as pilot:
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert any("again to exit" in line for line in app.plain_log)
        await pilot.press("ctrl+c")
        await pilot.pause()
    assert app.return_code is not None or not app.is_running


async def test_ctrl_c_copies_selected_text_instead_of_stopping(tmp_path, monkeypatch):
    copied = []
    app = make_app(tmp_path, [text("ok")])
    monkeypatch.setattr(PcoderApp, "copy_text", lambda self, t: copied.append(t))
    async with app.run_test(size=(110, 40)) as pilot:
        box = app.query_one(PromptBox)
        box.text = "copy me please"
        box.select_all()
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert copied == ["copy me please"]
        assert not any("again to exit" in line for line in app.plain_log)  # did not arm quit
        assert any("copied" in line for line in app.plain_log)


async def test_copy_command_copies_last_reply(tmp_path, monkeypatch):
    copied = []
    app = make_app(tmp_path, [text("the final answer")])
    monkeypatch.setattr(PcoderApp, "copy_text", lambda self, t: copied.append(t))
    async with app.run_test(size=(110, 40)) as pilot:
        await send(app, pilot, "/copy")
        assert copied == [] and any("nothing to copy" in line for line in app.plain_log)
        await send(app, pilot, "question")
        await send(app, pilot, "/copy")
        assert copied == ["the final answer"]


async def test_ctrl_v_pastes_the_system_clipboard_with_newlines(tmp_path, monkeypatch):
    monkeypatch.setattr(ui_tui, "read_clipboard", lambda: "first line\nsecond line")
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(110, 40)) as pilot:
        box = app.query_one(PromptBox)
        box.text = "before: "
        box.move_cursor((0, 8))
        await pilot.press("ctrl+v")
        assert box.text == "before: first line\nsecond line"
        await pilot.press("shift+insert")
        assert box.text.count("first line") == 2


async def test_paste_replaces_a_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(ui_tui, "read_clipboard", lambda: "NEW")
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(110, 40)) as pilot:
        box = app.query_one(PromptBox)
        box.text = "old text"
        box.select_all()
        await pilot.press("ctrl+v")
        assert box.text == "NEW"


def test_clipboard_read_never_crashes_and_returns_text():
    from pcoder.clipboard import read_clipboard

    assert isinstance(read_clipboard(), str)  # real system clipboard; content is not inspected


async def test_copy_all_command_is_gone_and_help_does_not_list_every_command(tmp_path):
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(110, 40)) as pilot:
        await send(app, pilot, "/copy all")
        assert any("unknown command" in line for line in app.plain_log)
        assert not any(c.name == "/copy all" for c in ui_tui.COMMANDS)
        assert "/sessions" not in ui_tui.HELP_TEXT  # commands are browsed with the / popup


async def test_app_survives_a_dialog_left_open_while_timers_and_ctrl_c_fire(tmp_path):
    ws = Workspace(tmp_path)
    script = [tool_call("run_shell", '{"command": "echo rm 1"}'), text("finished")]
    app = make_app(tmp_path, script, lambda approve, ask: build_tools(ws, approve, ask))
    async with app.run_test(size=(110, 40)) as pilot:
        app.query_one(PromptBox).text = "go"
        await pilot.press("enter")
        for _ in range(100):
            if isinstance(app.screen, ApprovalScreen):
                break
            await pilot.pause(0.05)
        assert isinstance(app.screen, ApprovalScreen)
        await pilot.pause(1.0)  # several status-bar timer ticks fire while the dialog is open
        await pilot.press("ctrl+c")  # stopping with a dialog open must not crash either
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=15)
        assert not app._busy


async def test_status_refresh_tolerates_a_missing_status_bar(tmp_path):
    # The 0.25 s timer can fire while the app is starting up or shutting down, when the
    # status bar does not exist; that used to raise NoMatches and show a crash trace.
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(110, 40)) as pilot:
        await app._main("#status").remove()
        await pilot.pause()
        app._refresh_status()  # must not raise
        app._tick()
