import asyncio

import pytest
from fakes import FakeAdapter, text, tool_call

from pcoder import wiring
from pcoder.agent.loop import AgentLoop, ToolDef
from pcoder.agent.streaming import LLMStreamer
from pcoder.agent.subagent import EXCLUDED, make_dispatch_tool
from pcoder.config import LLMConfig
from pcoder.ledger import Ledger
from pcoder.session import ActiveSession
from pcoder.tools import process
from pcoder.tools.registry import READ_ONLY_TOOLS, build_tools
from pcoder.tools.workspace import Workspace


@pytest.fixture(autouse=True)
def reset_cancel():
    process.CANCEL.clear()
    yield
    process.CANCEL.clear()


@pytest.fixture
def project(tmp_path):
    (tmp_path / "a.py").write_text("def handler():\n    return 1\n", encoding="utf-8")
    return tmp_path


def real_tools(project):
    async def approve(c, t, r):
        return True

    return build_tools(Workspace(project), approve)


def helper(project, script, **kw):
    adapter = FakeAdapter(script)
    tool = make_dispatch_tool(lambda: LLMStreamer(adapter, base_delay=0), real_tools(project), project,
                              max_tokens=1000, context_limit=None, **kw)
    return tool, adapter


async def test_helper_explores_read_only_and_returns_a_short_answer(project):
    tool, adapter = helper(project, [tool_call("read_file", '{"path": "a.py"}'),
                                     text("handler() is defined in a.py line 1 and returns 1")])
    out = await tool.handler({"question": "where is handler defined?"})
    assert out.startswith("[research helper: 2 steps]")
    assert "a.py line 1" in out
    offered = set(adapter.tools_seen[0])
    assert {"read_file", "search_content", "find_files", "git_diff"} <= offered
    assert not offered & {"write_file", "edit_file", "multi_edit", "run_shell", "delete_file",
                          "move_file", "run_tests", "ask_user", "todo_write", "dispatch_agent",
                          "submit_plan"}


async def test_empty_question_is_an_error(project):
    tool, _ = helper(project, [text("x")])
    assert "Error" in await tool.handler({"question": "  "})


async def test_helper_tokens_are_reported_for_the_ledger(project):
    seen = []
    tool, _ = helper(project, [text("done")], on_usage=lambda *a: seen.append(a))
    await tool.handler({"question": "q"})
    assert seen == [(5, 2, 0, 0)]


async def test_helper_stops_at_its_step_cap_and_says_so(project):
    tool, _ = helper(project, [tool_call("list_dir", "{}")], max_steps=3)
    out = await tool.handler({"question": "q"})
    assert "stopped: max_steps" in out and "3 steps" in out


async def test_helper_respects_the_budget_check(project):
    tool, adapter = helper(project, [text("never")], budget_check=lambda: "daily limit reached")
    out = await tool.handler({"question": "q"})
    assert "budget_exhausted" in out and "daily limit reached" in out and adapter.calls == 0


async def test_cancelling_stops_the_helper(project):
    class Slow:
        async def stream_chat(self, messages, tools, *, max_tokens, model=None):
            from pcoder.provider.adapter import LLMChunk
            yield LLMChunk(text="thinking")
            await asyncio.sleep(30)

    tool = make_dispatch_tool(lambda: LLMStreamer(Slow()), real_tools(project), project,
                              max_tokens=100, context_limit=None)
    task = asyncio.create_task(tool.handler({"question": "q"}))
    await asyncio.sleep(0.5)
    process.CANCEL.set()  # what Esc does in the interface
    out = await asyncio.wait_for(task, timeout=10)
    assert "cancelled" in out


async def test_a_helper_with_no_answer_says_so(project):
    tool, _ = helper(project, [[]])  # an empty reply every time
    out = await tool.handler({"question": "q"})
    assert "produced no answer" in out


async def test_parent_agent_gets_the_helpers_answer_fenced_as_untrusted(project):
    sub_adapter = FakeAdapter([text("the answer is 42")])
    tool = make_dispatch_tool(lambda: LLMStreamer(sub_adapter, base_delay=0), real_tools(project),
                              project, max_tokens=100, context_limit=None)
    parent = AgentLoop(
        LLMStreamer(FakeAdapter([tool_call("dispatch_agent", '{"question": "meaning?"}'),
                                 text("It is 42.")]), base_delay=0), [tool])
    events = [e async for e in parent.run("ask the helper")]
    result = next(m for m in parent.messages if m["role"] == "tool")["content"]
    assert result.startswith('<untrusted_content source="dispatch_agent">') and "the answer is 42" in result
    assert events[-1]["stop_reason"] == "end_turn"
    assert len(parent.messages) < 8  # the helper's own exploration never entered this conversation


def test_helper_is_allowed_in_plan_mode_but_never_runs_in_parallel():
    assert "dispatch_agent" in READ_ONLY_TOOLS
    assert {"ask_user", "todo_write", "dispatch_agent"} <= EXCLUDED


def test_runtime_registers_the_helper_and_shares_the_loop_for_accounting(tmp_path, monkeypatch):
    monkeypatch.setattr(wiring, "Ledger", lambda: Ledger(tmp_path / "ledger.sqlite"))
    cfg = LLMConfig("openai_compat", "https://example.invalid/v1", "k" * 12, "m", 32000, 1000)
    root = tmp_path / "proj"
    root.mkdir()
    rt = wiring.build_runtime(cfg, root, None, None, ActiveSession(root, base=tmp_path / "db"))
    tool: ToolDef = rt.loop._tools["dispatch_agent"]
    assert tool.untrusted and not tool.read_only
    assert "dispatch_agent" in {s["function"]["name"] for s in (rt.loop._tool_specs() or [])}
    rt.loop.enter_plan_mode()
    assert "dispatch_agent" in {s["function"]["name"] for s in rt.loop._tool_specs()}
    rt.close()
