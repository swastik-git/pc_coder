"""Code blocks with real line numbers, diffs, shell logs, the agents panel and the shell-log flag."""

from __future__ import annotations

import asyncio
import sys

import pytest
from fakes import FakeAdapter, text, tool_call

from pcoder.agent.loop import AgentLoop
from pcoder.agent.streaming import LLMStreamer
from pcoder.agent.subagent import BackgroundAgents
from pcoder.config import ConfigError, load_config
from pcoder.jobs import JobManager
from pcoder.tools import process
from pcoder.tools.registry import build_tools
from pcoder.tools.workspace import Workspace
from pcoder.ui_blocks import (
    ADD_BG,
    AgentLine,
    AgentPanel,
    CodeBlock,
    DiffBlock,
    GutterStatic,
    ShellBlock,
    build_diff,
    diff_stats,
    highlight_lines,
    language_for,
    parse_fence_info,
    parse_numbered_output,
    split_fences,
    strip_untrusted,
    summarise_agents,
)
from pcoder.ui_tui import PcoderApp, PromptBox


@pytest.fixture(autouse=True)
def reset_cancel():
    process.CANCEL.clear()
    yield
    process.CANCEL.clear()


# ----- pure helpers -------------------------------------------------------------------------


def numbered(n):
    return "".join(f"line {i}\n" for i in range(1, n + 1))


def test_diff_uses_the_real_line_numbers_of_the_file():
    old = numbered(40)
    new = old.replace("line 25\n", "line 25 changed\n")
    rows = build_diff(old, new)
    assert [(r.number, r.marker) for r in rows] == [
        (22, " "), (23, " "), (24, " "), (25, "-"), (25, "+"), (26, " "), (27, " "), (28, " ")]
    assert rows[3].text == "line 25" and rows[4].text == "line 25 changed"
    assert diff_stats(rows) == (1, 1)


def test_diff_of_a_new_file_is_all_additions_and_distant_changes_get_a_gap():
    rows = build_diff(None, "a\nb\n")
    assert [(r.number, r.marker) for r in rows] == [(1, "+"), (2, "+")]
    old = numbered(60)
    new = old.replace("line 5\n", "five\n").replace("line 55\n", "fifty-five\n")
    rows = build_diff(old, new)
    assert any(r.marker == "~" for r in rows)  # a separator between the two hunks
    assert [r.number for r in rows if r.marker == "+"] == [5, 55]


def test_deleting_lines_numbers_them_by_their_old_position():
    rows = build_diff(numbered(10), numbered(10).replace("line 6\nline 7\n", ""))
    assert [(r.number, r.marker) for r in rows if r.marker == "-"] == [(6, "-"), (7, "-")]


def test_huge_diffs_are_refused_not_computed():
    rows = build_diff("x\n" * 15000, "y\n" * 15000)
    assert len(rows) == 1 and rows[0].marker == "~" and "too large" in rows[0].text


def test_read_file_output_is_parsed_with_its_real_numbers():
    out = "# a.py (500 lines)\n    42\tdef f():\n    43\t    return 1\n    44\t\n[more below]"
    assert parse_numbered_output(out) == (42, ["def f():", "    return 1", ""])
    assert parse_numbered_output("no numbers here") is None
    assert parse_numbered_output("     1\ta\n     5\tb") == (1, ["a"])  # stops at a gap


def test_fence_info_variants():
    assert parse_fence_info("go src/a.go:42") == ("go", "src/a.go", 42)
    assert parse_fence_info('python title="x/y.py"') == ("python", "x/y.py", 1)
    assert parse_fence_info("ts path=a.ts:7-9") == ("ts", "a.ts", 7)
    assert parse_fence_info("py") == ("py", None, 1)
    assert parse_fence_info("main.go:3") == ("go", "main.go", 3)
    assert parse_fence_info("") == ("", None, 1)


def test_split_fences_handles_prose_code_unclosed_and_tilde():
    segs = split_fences("Intro\n\n```go main.go:10\nfunc main() {}\n```\n\nOutro")
    assert [s.kind for s in segs] == ["prose", "code", "prose"]
    assert segs[1].path == "main.go" and segs[1].start == 10 and segs[1].text == "func main() {}"
    assert split_fences("no code at all")[0].kind == "prose"
    unclosed = split_fences("```py\nx = 1\ny = 2")
    assert unclosed[0].kind == "code" and unclosed[0].text == "x = 1\ny = 2"
    tilde = split_fences("~~~\nraw\n~~~\n")
    assert tilde[0].kind == "code" and tilde[0].text == "raw"
    nested = split_fences("````md\n```py\ninner\n```\n````")
    assert nested[0].kind == "code" and "```py" in nested[0].text


def test_highlighting_keeps_one_text_per_line_and_never_crashes():
    lines = highlight_lines("def f():\n\treturn 'x'\n\n", "python")
    assert [t.plain for t in lines] == ["def f():", "    return 'x'", "", ""]
    assert any(span.style for span in lines[0].spans)  # real colours
    assert all(span.style is not None and "on " not in str(span.style) for t in lines for span in t.spans)
    assert [t.plain for t in highlight_lines("a\nb", "no-such-language")] == ["a", "b"]
    assert len(highlight_lines("", "go")) == 1


def test_language_detection_and_untrusted_stripping():
    assert language_for("src/App.tsx") == "tsx" and language_for("main.go") == "go"
    assert language_for("Makefile") == "make" and language_for("mystery.xyz") == "text"
    wrapped = '<untrusted_content source="run_shell">\nhello\n</untrusted_content>'
    assert strip_untrusted(wrapped) == "hello" and strip_untrusted("plain") == "plain"


def test_agent_summary_line():
    done = [AgentLine("a1", "t", "done", "", 5, 12.0), AgentLine("a2", "u", "done", "", 3, 9.0)]
    assert summarise_agents(done) == "✓ 2 background agents finished in 12s: a1 (5 steps), a2 (3 steps)"
    assert "1 background agent finished" in summarise_agents(done[:1])


# ----- the app ------------------------------------------------------------------------------


def make_app(tmp_path, script, **kw):
    ws = Workspace(tmp_path)

    def make_loop(approve, ask):
        return AgentLoop(LLMStreamer(FakeAdapter(script), base_delay=0), build_tools(ws, approve, ask),
                         context_limit=32000, token_budget=1_000_000)

    return PcoderApp(make_loop, model_label="Test", root=tmp_path, session_budget=10**6,
                     daily_budget=2 * 10**6, **kw)


async def run_turn(app, pilot, prompt="go"):
    app.query_one(PromptBox).text = prompt
    await pilot.press("enter")
    await app.workers.wait_for_complete()
    await pilot.pause()
    await pilot.pause()


async def test_an_edit_shows_a_diff_with_real_numbers_and_tints(tmp_path):
    (tmp_path / "f.py").write_text(numbered(30), encoding="utf-8")
    script = [tool_call("edit_file", '{"path": "f.py", "old_string": "line 20", "new_string": "twenty"}'),
              text("done")]
    app = make_app(tmp_path, script)
    async with app.run_test(size=(100, 50)) as pilot:
        await run_turn(app, pilot)
        block = app.query(DiffBlock).first()
        assert block.path == "f.py"
        assert [(r.number, r.marker) for r in block.rows if r.marker in "+-"] == [(20, "-"), (20, "+")]
        rows = list(block.query(".diff-row"))
        assert [r.has_class("add") for r in rows].count(True) == 1
        assert [r.has_class("del") for r in rows].count(True) == 1
        gutters = [str(g.render()) for g in block.query(GutterStatic)]
        assert any("20 -" in g for g in gutters) and any("20 +" in g for g in gutters)
        assert (tmp_path / "f.py").read_text(encoding="utf-8").count("twenty") == 1


async def test_writing_a_new_file_shows_everything_as_added(tmp_path):
    script = [tool_call("write_file", '{"path": "new.go", "content": "package main\\n\\nfunc main() {}\\n"}'),
              text("done")]
    app = make_app(tmp_path, script)
    async with app.run_test(size=(100, 40)) as pilot:
        await run_turn(app, pilot)
        block = app.query(DiffBlock).first()
        assert diff_stats(block.rows) == (3, 0) and block.lang == "go"


async def test_a_failed_edit_shows_no_diff(tmp_path):
    (tmp_path / "f.py").write_text("a\n", encoding="utf-8")
    script = [tool_call("edit_file", '{"path": "f.py", "old_string": "zzz", "new_string": "y"}'), text("done")]
    app = make_app(tmp_path, script)
    async with app.run_test(size=(100, 40)) as pilot:
        await run_turn(app, pilot)
        assert not list(app.query(DiffBlock))


async def test_read_file_shows_a_collapsed_block_with_the_real_first_line(tmp_path):
    (tmp_path / "big.txt").write_text(numbered(80), encoding="utf-8")
    script = [tool_call("read_file", '{"path": "big.txt", "start_line": 42, "end_line": 50}'), text("done")]
    app = make_app(tmp_path, script)
    async with app.run_test(size=(100, 40)) as pilot:
        await run_turn(app, pilot)
        block = app.query(CodeBlock).first()
        assert block.start == 42 and block.collapsed and block.path == "big.txt"
        assert block.lines()[0] == "line 42" and len(block.lines()) == 9
        body = block.query_one(".code-body")
        assert not body.display
        await pilot.click(".block-path")  # expand
        assert block.query_one(".code-body").display
        gutter = str(block.query_one(GutterStatic).render())
        assert gutter.split("\n")[0].strip() == "42" and gutter.split("\n")[-1].strip() == "50"


async def test_labelled_code_in_a_reply_starts_at_its_real_line_and_can_be_copied(tmp_path, monkeypatch):
    copied = []
    monkeypatch.setattr(PcoderApp, "copy_text", lambda self, t: copied.append(t))
    app = make_app(tmp_path, [text("See:\n\n```go main.go:42\nfunc a() {}\nfunc b() {}\n```\nDone.")])
    async with app.run_test(size=(100, 40)) as pilot:
        await run_turn(app, pilot)
        block = app.query(CodeBlock).first()
        assert block.start == 42 and block.lang == "go" and block.path == "main.go"
        gutter = str(block.query_one(GutterStatic).render())
        assert gutter.split("\n") == ["42", "43"]
        await pilot.click(".copy-button")
        assert copied == ["func a() {}\nfunc b() {}"]  # the code only, no line numbers


async def test_gutters_cannot_be_selected_so_copying_never_includes_numbers(tmp_path):
    assert GutterStatic.ALLOW_SELECT is False


async def test_shell_commands_show_a_live_block_that_ends_ok_or_failed(tmp_path):
    script = [tool_call("run_shell", '{"command": "python -c \\"print(\'hello\')\\""}', "c1"),
              tool_call("run_shell", '{"command": "python -c \\"import sys; sys.exit(3)\\""}', "c2"),
              text("done")]
    app = make_app(tmp_path, script)
    async with app.run_test(size=(100, 40)) as pilot:
        await run_turn(app, pilot)
        blocks = list(app.query(ShellBlock))
        assert [b.state for b in blocks] == ["ok", "failed"]
        assert "exit 0" in blocks[0].detail and "exit 3" in blocks[1].detail
        assert blocks[0].lines[0].plain == "hello"
        assert any(line.startswith("$ ") for line in app.plain_log)


async def test_long_output_is_condensed_and_expands_on_click(tmp_path):
    cmd = "python -c \\\"print('\\\\n'.join(f'row {i}' for i in range(30)))\\\""
    app = make_app(tmp_path, [tool_call("run_shell", '{"command": "' + cmd + '"}'), text("done")])
    async with app.run_test(size=(100, 40)) as pilot:
        await run_turn(app, pilot)
        block = app.query_one(ShellBlock)
        assert len(block.lines) == 30 and not block.expanded
        shown = str(block._tail.render())
        assert "row 29" in shown and "row 0" not in shown and "earlier lines" in shown
        await pilot.click(".shell-head")
        assert block.expanded and "row 0" in str(block._tail.render())


async def test_shell_logs_can_be_switched_off(tmp_path):
    script = [tool_call("run_shell", '{"command": "python -c \\"print(1)\\""}'), text("done")]
    app = make_app(tmp_path, script, show_shell_logs=False)
    async with app.run_test(size=(100, 40)) as pilot:
        await run_turn(app, pilot)
        assert not list(app.query(ShellBlock))
        assert any(line.startswith("> run_shell") for line in app.plain_log)  # the one-line entry stays


def test_the_env_flag_is_parsed_strictly(monkeypatch, tmp_path):
    base = {"PCODER_BASE_URL": "http://x", "PCODER_API_KEY": "k", "PCODER_MODEL": "m"}
    for k, v in base.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("PCODER_SHOW_SHELL_LOGS", raising=False)
    assert load_config(env_file=None).show_shell_logs is True
    for raw, expected in [("false", False), ("FALSE", False), ("0", False), ("no", False), ("off", False),
                          ("true", True), ("1", True), ("On", True), ("", True)]:
        monkeypatch.setenv("PCODER_SHOW_SHELL_LOGS", raw)
        assert load_config(env_file=None).show_shell_logs is expected, raw
    monkeypatch.setenv("PCODER_SHOW_SHELL_LOGS", "maybe")
    with pytest.raises(ConfigError, match="PCODER_SHOW_SHELL_LOGS"):
        load_config(env_file=None)


class SlowResearcher:
    def __init__(self):
        self.release = asyncio.Event()

    async def run(self, question, cancel, follow_user_cancel=True, on_event=None):
        if on_event:
            on_event({"type": "step_start", "step": 1})
            on_event({"type": "tool_start", "name": "read_file", "args": {"path": "auth.ts"}})
        await self.release.wait()
        return "found it", 2, ""


async def test_agents_panel_shows_each_running_agent_then_collapses_to_a_summary(tmp_path):
    app = make_app(tmp_path, [text("ok")])
    researcher = SlowResearcher()
    agents = BackgroundAgents(researcher)  # type: ignore[arg-type]
    async with app.run_test(size=(110, 40)) as pilot:
        app.set_jobs(JobManager(tmp_path, tmp_path / "jobs"), agents)
        panel = app.query_one(AgentPanel)
        assert not panel.display
        agents.start("Refactor the auth module")
        agents.start("Write tests for login")
        await pilot.pause()
        app._tick()
        await pilot.pause()
        assert panel.display
        shown = str(panel.render())
        assert "Agents · 2 running" in shown and "a1" in shown and "a2" in shown
        assert "Refactor the auth module" in shown and "→ read_file auth.ts" in shown
        researcher.release.set()
        for run in agents.list():
            await run.task
        app._tick()
        await pilot.pause()
        assert not panel.display
        await pilot.pause()
        assert any("2 background agents finished" in line for line in app.plain_log)
        # the per-agent notices were replaced by that single summary, not repeated
        assert not any(line.startswith("[background agent") for line in app.plain_log)


async def test_a_helper_that_ends_before_the_panel_sees_it_still_reports(tmp_path):
    app = make_app(tmp_path, [text("ok")])
    researcher = SlowResearcher()
    researcher.release.set()
    agents = BackgroundAgents(researcher)  # type: ignore[arg-type]
    async with app.run_test(size=(110, 40)) as pilot:
        app.set_jobs(JobManager(tmp_path, tmp_path / "jobs"), agents)
        agents.start("quick question")
        await agents.get("a1").task
        app._tick()
        await pilot.pause()
        await pilot.pause()
        assert any("background agent a1" in line for line in app.plain_log)


async def test_a_divider_separates_turns(tmp_path):
    app = make_app(tmp_path, [text("one"), text("two")])
    async with app.run_test(size=(100, 40)) as pilot:
        await run_turn(app, pilot, "first")
        assert not list(app.query(".turn-rule"))
        await run_turn(app, pilot, "second")
        assert len(list(app.query(".turn-rule"))) == 1


def test_python_executable_for_the_shell_tests_exists():
    assert sys.executable  # the shell tests above call python through the system shell


async def test_added_and_removed_rows_really_get_green_and_red_backgrounds(tmp_path):
    (tmp_path / "f.py").write_text("a\nb\nc\n", encoding="utf-8")
    script = [tool_call("edit_file", '{"path": "f.py", "old_string": "b", "new_string": "B"}'), text("done")]
    app = make_app(tmp_path, script)
    async with app.run_test(size=(100, 40)) as pilot:
        await run_turn(app, pilot)
        add = app.query(".diff-row.add").first()
        gone = app.query(".diff-row.del").first()
        context = app.query(".diff-row.ctx").first()
        assert add.styles.background.hex == ADD_BG.upper()
        assert gone.styles.background.hex.upper() == "#34171B"
        assert context.styles.background.a == 0  # unchanged lines have no tint
