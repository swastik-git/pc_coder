import pytest
from fakes import FakeAdapter, text

from pcoder.agent.loop import AgentLoop
from pcoder.agent.streaming import LLMStreamer
from pcoder.tools.registry import build_tools
from pcoder.tools.workspace import Workspace, WorkspaceError
from pcoder.verify import ProjectChecker

SRC = "class A:\n    def f(self):\n        return 1\n"


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "m.py").write_text(SRC, encoding="utf-8")
    return Workspace(tmp_path)


def test_exact_edit_still_works(ws):
    ws.edit_text("m.py", "return 1", "return 2")
    assert "return 2" in (ws.root / "m.py").read_text()


def test_whitespace_tolerant_match_reindents(ws):
    # model dropped the indentation of the old text and gave new text at column 0
    ws.edit_text("m.py", "def f(self):\nreturn 1", "def f(self):\n    return 3")
    assert (ws.root / "m.py").read_text() == "class A:\n    def f(self):\n        return 3\n"


def test_fuzzy_match_rejects_ambiguous_and_missing(ws):
    (ws.root / "d.py").write_text("x = 1\nx = 1\n", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="2 places"):
        ws.edit_text("d.py", "x = 1", "x = 2")
    with pytest.raises(WorkspaceError, match="not found"):
        ws.edit_text("m.py", "return 99", "x")


def test_multi_edit_is_all_or_nothing(ws):
    original = (ws.root / "m.py").read_text()
    with pytest.raises(WorkspaceError, match="edit 2 of 2"):
        ws.apply_edits("m.py", [("return 1", "return 5"), ("missing", "x")])
    assert (ws.root / "m.py").read_text() == original  # first edit was not kept


def test_multi_edit_applies_in_order(ws):
    ws.apply_edits("m.py", [("class A", "class B"), ("return 1", "return 4")])
    body = (ws.root / "m.py").read_text()
    assert "class B" in body and "return 4" in body


def test_writes_are_tracked_for_checks(ws):
    assert ws.touched == set()
    ws.write_text("n.py", "x = 1\n")
    ws.edit_text("m.py", "return 1", "return 2")
    assert ws.touched == {"n.py", "m.py"}


def test_checker_reports_syntax_error_and_passes_clean_code(ws):
    checker = ProjectChecker(ws)
    checker.turn_start()
    ws.write_text("bad.py", "def broken(:\n")
    report = checker.check()
    assert report and "bad.py" in report
    checker.turn_start()
    ws.write_text("good.py", "def ok():\n    return 1\n")
    assert checker.check() is None


def test_loop_sends_agent_back_when_checks_fail():
    problems = iter(["lint error in m.py", None])
    script = [text("done"), text("fixed")]
    loop = AgentLoop(
        LLMStreamer(FakeAdapter(script)),
        before_done=lambda: next(problems),
    )
    import asyncio

    async def go():
        return [e async for e in loop.run("go")]

    events = asyncio.run(go())
    assert any(e["type"] == "recovery" and "checks failed" in e["reason"] for e in events)
    assert events[-1]["stop_reason"] == "end_turn"
    assert any(m["content"] == "lint error in m.py" for m in loop.messages)


def test_multi_edit_tool_is_registered(ws):
    names = {t.name for t in build_tools(ws, lambda c, t, r: None)}
    assert "multi_edit" in names
