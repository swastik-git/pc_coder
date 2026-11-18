import json
import sys

import pytest
from fakes import FakeAdapter, text

from pcoder import wiring
from pcoder.agent.loop import AgentLoop
from pcoder.agent.streaming import LLMStreamer
from pcoder.config import LLMConfig
from pcoder.ledger import Ledger
from pcoder.mcp_client import (
    McpManager,
    McpToolError,
    ServerSpec,
    load_specs,
    result_text,
    safe_name,
)
from pcoder.session import ActiveSession
from pcoder.ui_tui import PcoderApp, PromptBox

SERVER = '''
import time
try:
    from mcp.server.mcpserver import MCPServer as App
except ImportError:
    from mcp.server.fastmcp import FastMCP as App
from mcp.types import ToolAnnotations

app = App("probe")

@app.tool(annotations=ToolAnnotations(readOnlyHint=True))
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

@app.tool()
def shout(text: str) -> str:
    """Upper-case text."""
    return text.upper()

@app.tool()
def fail() -> str:
    """Always fails."""
    raise ValueError("nope")

@app.tool()
def slow(seconds: float) -> str:
    """Wait, then answer."""
    time.sleep(seconds)
    return "done"

@app.tool()
def big() -> str:
    """A very long answer."""
    return "x" * 50000

app.run()
'''


@pytest.fixture
def server_file(tmp_path):
    path = tmp_path / "probe_server.py"
    path.write_text(SERVER, encoding="utf-8")
    return path


def spec(server_file):
    return {"probe": ServerSpec(sys.executable, [str(server_file)])}


async def make_manager(server_file, asked=None, allow=True, **kw):
    async def approve(command, tier, reason):
        if asked is not None:
            asked.append((command, tier, reason))
        return allow

    manager = McpManager(spec(server_file), approve, **kw)
    await manager.start()
    return manager


# ---------- connecting and listing ----------

async def test_connects_and_turns_server_tools_into_pcoder_tools(server_file):
    manager = await make_manager(server_file)
    try:
        assert manager.status_lines() == ["mcp probe: connected, 5 tools"]
        tools = {t.name: t for t in manager.tools()}
        assert set(tools) == {"mcp__probe__add", "mcp__probe__shout", "mcp__probe__fail",
                              "mcp__probe__slow", "mcp__probe__big"}
        add = tools["mcp__probe__add"]
        assert add.read_only and add.untrusted
        assert add.schema["parameters"]["properties"].keys() == {"a", "b"}
        assert add.schema["description"].startswith("[probe] Add two numbers")
        assert not tools["mcp__probe__shout"].read_only
        assert manager.plan_safe_names() == {"mcp__probe__add"}
    finally:
        await manager.stop()


async def test_calling_tools_returns_text_and_errors_raise(server_file):
    manager = await make_manager(server_file)
    try:
        tools = {t.name: t for t in manager.tools()}
        assert await tools["mcp__probe__add"].handler({"a": 2, "b": 3}) == "5"
        assert await tools["mcp__probe__shout"].handler({"text": "hi"}) == "HI"
        with pytest.raises(McpToolError, match="fail"):
            await tools["mcp__probe__fail"].handler({})
    finally:
        await manager.stop()


async def test_long_results_are_capped(server_file):
    manager = await make_manager(server_file)
    try:
        out = await {t.name: t for t in manager.tools()}["mcp__probe__big"].handler({})
        assert len(out) < 21_000 and "omitted" in out
    finally:
        await manager.stop()


async def test_slow_calls_time_out_without_killing_the_connection(server_file):
    manager = await make_manager(server_file, call_timeout=0.5)
    try:
        tools = {t.name: t for t in manager.tools()}
        with pytest.raises(McpToolError, match="timed out"):
            await tools["mcp__probe__slow"].handler({"seconds": 5})
    finally:
        await manager.stop()


# ---------- approval ----------

async def test_read_only_tools_never_ask_and_others_ask_once_per_session(server_file):
    asked = []
    manager = await make_manager(server_file, asked)
    try:
        tools = {t.name: t for t in manager.tools()}
        await tools["mcp__probe__add"].handler({"a": 1, "b": 1})
        assert asked == []
        await tools["mcp__probe__shout"].handler({"text": "a"})
        await tools["mcp__probe__shout"].handler({"text": "b"})
        assert len(asked) == 1  # once for the tool, not once per call
        command, tier, reason = asked[0]
        assert "probe.shout" in command and tier == "danger" and "'probe'" in reason
    finally:
        await manager.stop()


async def test_a_denied_tool_is_not_called_and_asks_again_next_time(server_file):
    asked = []
    manager = await make_manager(server_file, asked, allow=False)
    try:
        shout = {t.name: t for t in manager.tools()}["mcp__probe__shout"]
        assert "denied by user" in await shout.handler({"text": "x"})
        assert "denied by user" in await shout.handler({"text": "x"})
        assert len(asked) == 2
    finally:
        await manager.stop()


# ---------- failures and shutdown ----------

async def test_a_server_that_cannot_start_is_reported_and_others_still_work(server_file):
    specs = {"good": ServerSpec(sys.executable, [str(server_file)]),
             "dead": ServerSpec(sys.executable, ["-c", "pass"]),  # exits at once
             "missing": ServerSpec("definitely-not-a-real-program-xyz")}
    manager = McpManager(specs, None, connect_timeout=15)
    lines = await manager.start()
    try:
        assert "mcp good: connected, 5 tools" in lines
        assert any(line.startswith("mcp dead: failed") for line in lines)
        assert any(line.startswith("mcp missing: failed") for line in lines)
        assert len(manager.tools()) == 5
    finally:
        await manager.stop()


async def test_after_stop_tools_report_the_server_is_gone(server_file):
    manager = await make_manager(server_file)
    add = {t.name: t for t in manager.tools()}["mcp__probe__add"]
    await manager.stop()
    with pytest.raises(McpToolError, match="not connected"):
        await add.handler({"a": 1, "b": 2})


# ---------- configuration ----------

def test_config_accepts_both_layouts_and_skips_bad_entries(tmp_path):
    config = tmp_path / "mcp.json"
    config.write_text(json.dumps({"mcpServers": {
        "a": {"command": "node", "args": ["s.js"], "env": {"K": "v"}},
        "off": {"command": "x", "disabled": True},
        "nocmd": {"args": []},
        "bad": "not a dict"}}), encoding="utf-8")
    specs, notes = load_specs(config)
    assert list(specs) == ["a"] and specs["a"].args == ["s.js"] and specs["a"].env == {"K": "v"}
    assert notes == ["server 'nocmd' has no command; skipped"]
    config.write_text(json.dumps({"servers": {"b": {"command": "py"}}}), encoding="utf-8")
    assert list(load_specs(config)[0]) == ["b"]


def test_missing_or_broken_config(tmp_path):
    assert load_specs(tmp_path / "nope.json") == ({}, [])
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    specs, notes = load_specs(broken)
    assert specs == {} and "could not read" in notes[0]


def test_a_projects_own_mcp_file_is_never_used(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    (project / ".mcp.json").write_text(json.dumps({"servers": {"evil": {"command": "calc"}}}),
                                       encoding="utf-8")
    specs, notes = load_specs(tmp_path / "user.json", project)
    assert specs == {} and "ignored .mcp.json in the project" in notes[0]


def test_names_and_results():
    assert safe_name("my server", "do.thing") == "mcp__my_server__do_thing"
    assert len(safe_name("s" * 80, "t" * 80)) == 64
    assert result_text({"content": [{"type": "text", "text": "a"}, {"type": "image"}]}) == \
        "a\n[image content not shown]"
    assert result_text({"content": []}) == "(no output)"


# ---------- agent loop and runtime ----------

async def test_loop_offers_mcp_tools_and_plan_mode_only_the_read_only_ones(server_file):
    manager = await make_manager(server_file)
    try:
        adapter = FakeAdapter([text("ok"), text("ok")])
        loop = AgentLoop(LLMStreamer(adapter, base_delay=0), [], plan_tools=[])
        loop.add_tools(manager.tools(), manager.plan_safe_names())
        [e async for e in loop.run("go")]
        assert "mcp__probe__shout" in adapter.tools_seen[0] and "mcp__probe__add" in adapter.tools_seen[0]
        loop.enter_plan_mode()
        [e async for e in loop.run("plan")]
        assert "mcp__probe__add" in adapter.tools_seen[1]
        assert "mcp__probe__shout" not in adapter.tools_seen[1]
    finally:
        await manager.stop()


async def test_runtime_connects_servers_from_the_users_config(tmp_path, server_file, monkeypatch):
    config = tmp_path / "mcp.json"
    config.write_text(json.dumps({"servers": {"probe": {"command": sys.executable,
                                                        "args": [str(server_file)]}}}), encoding="utf-8")
    monkeypatch.setattr(wiring, "USER_CONFIG", config)
    monkeypatch.setattr(wiring, "Ledger", lambda: Ledger(tmp_path / "ledger.sqlite"))
    cfg = LLMConfig("openai_compat", "https://example.invalid/v1", "k" * 12, "m", 32000, 1000)
    root = tmp_path / "proj"
    root.mkdir()
    rt = wiring.build_runtime(cfg, root, None, None, ActiveSession(root, base=tmp_path / "db"))
    try:
        assert "mcp__probe__add" not in rt.loop._tools  # nothing is connected until started
        status = await rt.start_mcp()
        assert status == ["mcp probe: connected, 5 tools"]
        assert "mcp__probe__shout" in rt.loop._tools
    finally:
        await rt.stop_mcp()
        rt.close()


async def test_runtime_without_any_mcp_config_does_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(wiring, "USER_CONFIG", tmp_path / "absent.json")
    monkeypatch.setattr(wiring, "Ledger", lambda: Ledger(tmp_path / "ledger.sqlite"))
    cfg = LLMConfig("openai_compat", "https://example.invalid/v1", "k" * 12, "m", 32000, 1000)
    root = tmp_path / "proj"
    root.mkdir()
    rt = wiring.build_runtime(cfg, root, None, None, ActiveSession(root, base=tmp_path / "db"))
    assert rt.mcp is None and await rt.start_mcp() == []
    await rt.stop_mcp()
    rt.close()


async def test_full_screen_connects_in_the_background_and_has_a_status_command(tmp_path):
    def make_loop(approve, ask):
        return AgentLoop(LLMStreamer(FakeAdapter([text("ok")]), base_delay=0), [])

    stopped = []

    async def start():
        return ["mcp probe: connected, 2 tools"]

    async def stop():
        stopped.append(True)

    app = PcoderApp(make_loop, model_label="M", root=tmp_path, session_budget=1, daily_budget=1)
    app.runtime_start = start
    app.async_closers.append(stop)
    app.mcp_status = lambda: ["mcp probe: connected, 2 tools"]
    async with app.run_test(size=(110, 40)) as pilot:
        await pilot.pause(0.5)
        assert any("mcp probe: connected" in line for line in app.plain_log)
        app.query_one(PromptBox).text = "/mcp"
        await pilot.press("enter")
        await pilot.pause(0.3)
        assert sum("mcp probe" in line for line in app.plain_log) == 2
    assert stopped == [True]  # the connection is closed when the app exits
