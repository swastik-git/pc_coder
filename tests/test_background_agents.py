"""Background research helpers: start, notice, answer, limits, stopping."""

from __future__ import annotations

import asyncio

import pytest
from fakes import FakeAdapter, text, tool_call

from pcoder import wiring
from pcoder.agent.loop import AgentLoop, ToolDef
from pcoder.agent.streaming import LLMStreamer
from pcoder.agent.subagent import (
    EXCLUDED,
    MAX_BACKGROUND,
    BackgroundAgents,
    Researcher,
    make_background_tools,
)
from pcoder.tools import process
from pcoder.tools.registry import READ_ONLY_TOOLS, build_tools
from pcoder.tools.workspace import Workspace


@pytest.fixture(autouse=True)
def reset_cancel():
    process.CANCEL.clear()
    yield
    process.CANCEL.clear()


class StubResearcher:
    """Finishes when released (or stops when cancelled), without any model."""

    def __init__(self):
        self.release = asyncio.Event()
        self.questions = []

    async def run(self, question, cancel, follow_user_cancel=True, on_event=None):
        self.questions.append(question)
        waiter = asyncio.ensure_future(self.release.wait())
        stopper = asyncio.ensure_future(cancel.wait())
        await asyncio.wait({waiter, stopper}, return_when=asyncio.FIRST_COMPLETED)
        for t in (waiter, stopper):
            t.cancel()
        if cancel.is_set():
            return "", 3, "cancelled"
        return f"answer to: {question}", 4, ""


def tools_for(agents):
    return {t.name: t for t in make_background_tools(agents)}


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


async def test_helper_runs_in_the_background_and_reports_back():
    stub = StubResearcher()
    agents = BackgroundAgents(stub)  # type: ignore[arg-type]
    drain = agents.subscribe()
    tools = tools_for(agents)
    started = await tools["dispatch_agent_background"].handler({"question": "how does auth work?"})
    assert started.startswith("started a1")
    assert "still running" in await tools["agent_status"].handler({"id": "a1"})
    assert drain() == []  # nothing to report yet
    stub.release.set()
    await agents.get("a1").task
    notices = drain()
    assert len(notices) == 1 and "a1" in notices[0] and "finished" in notices[0]
    assert drain() == []  # each notice is delivered once
    out = await tools["agent_status"].handler({"id": "a1"})
    assert "answer to: how does auth work?" in out and "4 steps" in out


async def test_status_without_id_lists_helpers_and_unknown_id_is_a_clear_error():
    agents = BackgroundAgents(StubResearcher())  # type: ignore[arg-type]
    tools = tools_for(agents)
    assert "no background agents" in await tools["agent_status"].handler({})
    await tools["dispatch_agent_background"].handler({"question": "q1"})
    assert "a1" in await tools["agent_status"].handler({})
    out = await tools["agent_status"].handler({"id": "zz"})
    assert out.startswith("Error:") and "a1" in out
    agents.cancel_all()


async def test_only_a_few_helpers_run_at_once():
    agents = BackgroundAgents(StubResearcher())  # type: ignore[arg-type]
    tools = tools_for(agents)
    for i in range(MAX_BACKGROUND):
        assert (await tools["dispatch_agent_background"].handler({"question": f"q{i}"})).startswith("started")
    out = await tools["dispatch_agent_background"].handler({"question": "one too many"})
    assert out.startswith("Error:") and str(MAX_BACKGROUND) in out
    agents.cancel_all()


async def test_stopping_a_helper_ends_it_and_frees_a_slot():
    stub = StubResearcher()
    agents = BackgroundAgents(stub)  # type: ignore[arg-type]
    drain = agents.subscribe()
    tools = tools_for(agents)
    await tools["dispatch_agent_background"].handler({"question": "slow one"})
    assert "stopping a1" in await tools["stop_agent"].handler({"id": "a1"})
    await agents.get("a1").task
    assert agents.get("a1").status == "stopped" and agents.running() == 0
    assert "was stopped" in drain()[0]
    assert "not running" in await tools["stop_agent"].handler({"id": "a1"})
    assert (await tools["stop_agent"].handler({"id": "nope"})).startswith("Error:")


async def test_a_crashing_helper_is_reported_not_raised():
    class Boom:
        async def run(self, *a, **k):
            raise ValueError("kaput")

    agents = BackgroundAgents(Boom())  # type: ignore[arg-type]
    drain = agents.subscribe()
    await make_background_tools(agents)[0].handler({"question": "q"})
    await agents.get("a1").task
    assert agents.get("a1").status == "failed" and "kaput" in agents.get("a1").answer
    assert "failed" in drain()[0]


async def test_disabled_helpers_explain_why():
    agents = BackgroundAgents(StubResearcher(), enabled=False)  # type: ignore[arg-type]
    out = await tools_for(agents)["dispatch_agent_background"].handler({"question": "q"})
    assert out.startswith("Error:") and "interactive" in out and "dispatch_agent" in out


async def test_empty_question_and_old_results_are_trimmed():
    stub = StubResearcher()
    stub.release.set()
    agents = BackgroundAgents(stub)  # type: ignore[arg-type]
    tools = tools_for(agents)
    assert (await tools["dispatch_agent_background"].handler({"question": "  "})).startswith("Error:")
    for i in range(30):
        await tools["dispatch_agent_background"].handler({"question": f"q{i}"})
        await agents.get(f"a{i + 1}").task
    assert len(agents.list()) <= 22


async def test_real_researcher_reads_files_in_the_background(tmp_path):
    (tmp_path / "a.py").write_text("def handler():\n    return 1\n", encoding="utf-8")

    async def approve(c, t, r):
        return True

    adapter = FakeAdapter([tool_call("read_file", '{"path": "a.py"}'),
                           text("handler is defined in a.py line 1")])
    researcher = Researcher(lambda: LLMStreamer(adapter, base_delay=0), build_tools(Workspace(tmp_path), approve),
                            tmp_path, max_tokens=1000, context_limit=None)
    agents = BackgroundAgents(researcher)
    await tools_for(agents)["dispatch_agent_background"].handler({"question": "where is handler?"})
    await agents.get("a1").task
    run = agents.get("a1")
    assert run.status == "done" and "a.py line 1" in run.answer and run.steps == 2


async def test_pressing_esc_does_not_kill_background_helpers():
    stub = StubResearcher()
    agents = BackgroundAgents(stub)  # type: ignore[arg-type]
    await tools_for(agents)["dispatch_agent_background"].handler({"question": "long task"})
    process.CANCEL.set()  # the user stopped the foreground request
    await settle()
    assert agents.running() == 1
    stub.release.set()
    await agents.get("a1").task
    assert agents.get("a1").status == "done"


def test_helpers_cannot_start_helpers_and_plan_mode_allows_them():
    assert {"dispatch_agent_background", "agent_status", "stop_agent"} <= EXCLUDED
    assert {"dispatch_agent_background", "agent_status"} <= READ_ONLY_TOOLS
    assert "stop_agent" not in READ_ONLY_TOOLS  # it changes something, so not in plan mode


async def test_a_finished_helper_notice_reaches_the_main_conversation():
    stub = StubResearcher()
    agents = BackgroundAgents(stub)  # type: ignore[arg-type]
    drain = agents.subscribe()
    tools = list(make_background_tools(agents))
    script = [tool_call("dispatch_agent_background", '{"question": "map the auth code"}'),
              text("started it, carrying on"),
              text("noted the helper result")]
    loop = AgentLoop(LLMStreamer(FakeAdapter(script), base_delay=0), tools, notices=drain)
    _ = [e async for e in loop.run("go")]
    stub.release.set()
    await agents.get("a1").task
    events = [e async for e in loop.run("anything new?")]
    assert any(e["type"] == "job_notice" and "a1" in e["text"] for e in events)
    assert any("agent_status a1" in str(m.get("content")) for m in loop.messages)


def test_runtime_has_the_tools_and_one_shot_runs_disable_them(tmp_path, monkeypatch):
    from pcoder.config import LLMConfig
    from pcoder.session import ActiveSession

    cfg = LLMConfig("openai_compat", "http://localhost:1", "key", "m", 32000, 1000)

    async def approve(c, t, r):
        return True

    async def ask(q, o):
        return ""

    state = tmp_path / "state"
    rt = wiring.build_runtime(cfg, tmp_path, approve, ask, session=ActiveSession(tmp_path, base=state / "s"),
                              state_dir=state)
    try:
        names = {t.name for t in rt.loop._tools.values()}
        assert {"dispatch_agent", "dispatch_agent_background", "agent_status", "stop_agent"} <= names
        assert rt.agents is not None and rt.agents.enabled
    finally:
        rt.close()
    rt2 = wiring.build_runtime(cfg, tmp_path, approve, ask, session=ActiveSession(tmp_path, base=state / "s2"),
                               state_dir=state, background=False)
    try:
        assert rt2.agents is not None and not rt2.agents.enabled
    finally:
        rt2.close()


def test_toolsdef_flags():
    agents = BackgroundAgents(StubResearcher())  # type: ignore[arg-type]
    by_name = {t.name: t for t in make_background_tools(agents)}
    assert by_name["agent_status"].untrusted  # a helper's answer came from reading untrusted files
    assert isinstance(by_name["stop_agent"], ToolDef)
