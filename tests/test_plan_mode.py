import asyncio

from fakes import FakeAdapter, text, tool_call

from pcoder.agent.loop import APPROVED_TEXT, PLAN_PREFIX, AgentLoop
from pcoder.agent.streaming import LLMStreamer
from pcoder.tools.registry import READ_ONLY_TOOLS, build_tools
from pcoder.tools.workspace import Workspace
from pcoder.ui_tui import PcoderApp, PlanScreen, PromptBox

PLAN = '{"plan": "1. edit a.py\\n2. run the tests"}'


def make_loop(tmp_path, script):
    ws = Workspace(tmp_path)

    async def approve(command, tier, reason):
        return True

    adapter = FakeAdapter(script)
    loop = AgentLoop(LLMStreamer(adapter, base_delay=0), build_tools(ws, approve),
                     plan_tools=READ_ONLY_TOOLS)
    return loop, adapter


async def run(loop, prompt="go"):
    return [e async for e in loop.run(prompt)]


async def test_plan_mode_offers_only_read_only_tools_plus_submit_plan(tmp_path):
    loop, adapter = make_loop(tmp_path, [tool_call("submit_plan", PLAN)])
    loop.enter_plan_mode()
    events = await run(loop)
    offered = set(adapter.tools_seen[0])
    assert "read_file" in offered and "submit_plan" in offered
    assert not offered & {"write_file", "edit_file", "multi_edit", "run_shell", "delete_file",
                          "move_file", "run_tests"}
    assert [e["type"] for e in events][-2:] == ["plan_ready", "done"]
    assert events[-1]["stop_reason"] == "plan_ready"
    assert loop.pending_plan.startswith("1. edit a.py")
    assert loop.messages[1]["content"].startswith(PLAN_PREFIX)  # the model is told it is planning


async def test_a_write_tool_called_in_plan_mode_is_refused_and_changes_nothing(tmp_path):
    script = [tool_call("write_file", '{"path": "x.txt", "content": "hello"}'),
              tool_call("submit_plan", PLAN)]
    loop, _ = make_loop(tmp_path, script)
    loop.enter_plan_mode()
    events = await run(loop)
    assert not (tmp_path / "x.txt").exists()
    refusal = next(e for e in events if e["type"] == "tool_output")["text"]
    assert "not available in plan mode" in refusal
    assert events[-1]["stop_reason"] == "plan_ready"


async def test_empty_plan_is_rejected_so_the_model_must_try_again(tmp_path):
    script = [tool_call("submit_plan", '{"plan": "  "}'), tool_call("submit_plan", PLAN)]
    loop, _ = make_loop(tmp_path, script)
    loop.enter_plan_mode()
    events = await run(loop)
    outputs = [e["text"] for e in events if e["type"] == "tool_output"]
    assert "plan is empty" in outputs[0]
    assert events[-1]["stop_reason"] == "plan_ready"


async def test_approving_switches_to_execute_and_restores_all_tools(tmp_path):
    loop, adapter = make_loop(tmp_path, [tool_call("submit_plan", PLAN), text("done")])
    loop.enter_plan_mode()
    await run(loop)
    plan = loop.approve_plan()
    assert plan.startswith("1. edit a.py") and loop.mode == "execute"
    assert loop.pending_plan is None
    await run(loop, APPROVED_TEXT)
    assert "write_file" in adapter.tools_seen[1] and "submit_plan" not in adapter.tools_seen[1]
    assert not loop.messages[-3]["content"].startswith(PLAN_PREFIX)  # no plan prefix any more


async def test_rejecting_keeps_plan_mode(tmp_path):
    loop, _ = make_loop(tmp_path, [tool_call("submit_plan", PLAN)])
    loop.enter_plan_mode()
    await run(loop)
    loop.reject_plan()
    assert loop.mode == "plan" and loop.pending_plan is None


async def test_submit_plan_does_not_exist_outside_plan_mode(tmp_path):
    loop, adapter = make_loop(tmp_path, [text("hi")])
    await run(loop)
    assert "submit_plan" not in adapter.tools_seen[0]


# ---------- full-screen app ----------

def make_app(tmp_path, script, monkeypatch):
    ws = Workspace(tmp_path)

    def factory(approve, ask):
        return AgentLoop(LLMStreamer(FakeAdapter(script), base_delay=0),
                         build_tools(ws, approve, ask), plan_tools=READ_ONLY_TOOLS)

    return PcoderApp(factory, model_label="M", root=tmp_path, session_budget=10**6,
                     daily_budget=10**6)


async def wait_for_plan_screen(app, pilot):
    for _ in range(100):
        if isinstance(app.screen, PlanScreen):
            return
        await pilot.pause(0.05)
    raise AssertionError("the plan dialog never appeared")


async def test_plan_command_shows_dialog_and_approval_runs_the_plan(tmp_path, monkeypatch):
    app = make_app(tmp_path, [tool_call("submit_plan", PLAN), text("all done")], monkeypatch)
    async with app.run_test(size=(110, 40)) as pilot:
        app.query_one(PromptBox).text = "/plan fix the bug"
        await pilot.press("enter")
        await wait_for_plan_screen(app, pilot)
        assert "PLAN MODE" in app.status_text()
        await pilot.press("y")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=15)
        await pilot.pause(0.5)
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=15)
        assert app.loop.mode == "execute"
        assert any("all done" in line for line in app.plain_log)
        assert any("plan approved" in line for line in app.plain_log)


async def test_rejecting_the_plan_stays_in_plan_mode(tmp_path, monkeypatch):
    app = make_app(tmp_path, [tool_call("submit_plan", PLAN), text("never")], monkeypatch)
    async with app.run_test(size=(110, 40)) as pilot:
        app.query_one(PromptBox).text = "/plan fix the bug"
        await pilot.press("enter")
        await wait_for_plan_screen(app, pilot)
        await pilot.press("n")
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=15)
        await pilot.pause(0.3)
        assert app.loop.mode == "plan" and app.loop.pending_plan is None
        assert not any("never" in line for line in app.plain_log)
        assert any("plan not approved" in line for line in app.plain_log)


async def test_pressing_enter_on_the_plan_dialog_does_not_approve(tmp_path, monkeypatch):
    app = make_app(tmp_path, [tool_call("submit_plan", PLAN), text("never")], monkeypatch)
    async with app.run_test(size=(110, 40)) as pilot:
        app.query_one(PromptBox).text = "/plan fix the bug"
        await pilot.press("enter")
        await wait_for_plan_screen(app, pilot)
        await pilot.press("enter")  # the focused button is "Keep planning"
        await asyncio.wait_for(app.workers.wait_for_complete(), timeout=15)
        await pilot.pause(0.3)
        assert app.loop.mode == "plan"
        assert not any("never" in line for line in app.plain_log)


async def test_plan_command_toggles_plan_mode(tmp_path, monkeypatch):
    app = make_app(tmp_path, [text("ok")], monkeypatch)
    async with app.run_test(size=(110, 40)) as pilot:
        for expected in ("plan", "execute", "plan"):
            app.query_one(PromptBox).text = "/plan"
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert app.loop.mode == expected
        assert "PLAN MODE" in app.status_text()
