"""Regression tests for the fixes and speed-ups from the 2026-11-19 code review."""

from __future__ import annotations

import asyncio
import inspect
import os
import stat
import sys
import time
from pathlib import Path

import pytest
from fakes import FakeAdapter, text

from pcoder import tokens
from pcoder.agent.loop import AgentLoop
from pcoder.agent.streaming import LLMStreamer
from pcoder.codeintel.index import CodeIndex
from pcoder.mdrender import render_markdown
from pcoder.tools import process
from pcoder.tools.process import MAX_STREAM_CHARS, run_command
from pcoder.tools.workspace import Workspace
from pcoder.verify import ProjectChecker


@pytest.fixture(autouse=True)
def reset_cancel():
    process.CANCEL.clear()
    yield
    process.CANCEL.clear()


# ----- commands: output is bounded while it is read ------------------------------------------


def test_huge_output_keeps_only_the_tail_and_says_so(tmp_path):
    script = tmp_path / "loud.py"
    script.write_text("import sys\nfor i in range(60000):\n    sys.stdout.write(f'line {i:06d} ' + 'x' * 20 + chr(10))\n",
                      encoding="utf-8")
    res = run_command([sys.executable, str(script)], str(tmp_path), 60)
    assert res.returncode == 0
    assert res.stdout.startswith("[... ") and "earlier characters not kept" in res.stdout
    assert res.stdout.rstrip().endswith("line 059999 " + "x" * 20)
    assert len(res.stdout) < MAX_STREAM_CHARS + 100


def test_small_output_is_untouched_and_stderr_is_separate(tmp_path):
    res = run_command([sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr)"],
                      str(tmp_path), 30)
    assert (res.stdout, res.stderr, res.returncode) == ("out\n", "err\n", 0)


def test_timeout_and_cancel_still_stop_the_command(tmp_path):
    start = time.monotonic()
    res = run_command([sys.executable, "-c", "import time; time.sleep(60)"], str(tmp_path), 1)
    assert res.timed_out and res.returncode is None and time.monotonic() - start < 20

    process.CANCEL.set()
    res = run_command([sys.executable, "-c", "import time; time.sleep(60)"], str(tmp_path), 60)
    assert res.cancelled and res.returncode is None


# ----- checks before "done" ------------------------------------------------------------------


def test_python_syntax_check_runs_in_process_and_writes_no_pycache(tmp_path):
    ws = Workspace(tmp_path)
    checker = ProjectChecker(ws)
    checker.turn_start()
    ws.write_text("good.py", "def ok():\n    return 1\n")
    ws.write_text("bad.py", "def broken(:\n    pass\n")
    report = checker.check()
    assert report and "py_compile failed for bad.py" in report and "SyntaxError" in report
    assert "good.py" not in report.split("ruff")[0]
    assert not (tmp_path / "__pycache__").exists()


async def test_slow_checks_do_not_freeze_the_event_loop():
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.05)

    def slow_check():
        time.sleep(0.6)  # like go build

    loop = AgentLoop(LLMStreamer(FakeAdapter([text("done")]), base_delay=0), before_done=slow_check)
    task = asyncio.create_task(ticker())
    events = [e async for e in loop.run("go")]
    task.cancel()
    assert ticks >= 6, "the event loop was blocked while the checks ran"
    assert {"type": "status", "text": "Checking the changed files"} in events
    assert not any(e["type"] == "recovery" and "checking" in e.get("reason", "") for e in events)


async def test_auto_context_runs_off_the_event_loop():
    seen = []

    def hint(message):
        seen.append(asyncio.get_event_loop_policy() is not None)
        try:
            asyncio.get_running_loop()
            seen.append("on-loop")
        except RuntimeError:
            seen.append("worker-thread")
        return ""

    loop = AgentLoop(LLMStreamer(FakeAdapter([text("ok")]), base_delay=0), context_hint=hint)
    _ = [e async for e in loop.run("go")]
    assert "worker-thread" in seen


async def test_esc_also_stops_a_conversation_summary():
    class Slow:
        async def stream_chat(self, messages, tools, *, max_tokens, model=None):
            await asyncio.sleep(30)
            yield None

    loop = AgentLoop(LLMStreamer(Slow(), base_delay=0), context_limit=10**6)
    cancel = asyncio.Event()
    loop._cancellation = cancel
    for i in range(10):
        loop.messages.append({"role": "user", "content": f"q{i}"})
        loop.messages.append({"role": "assistant", "content": f"a{i}"})
    asyncio.get_running_loop().call_later(0.2, cancel.set)
    from pcoder.agent.streaming import Cancelled
    start = time.monotonic()
    with pytest.raises(Cancelled):
        await loop._compact()
    assert time.monotonic() - start < 5


# ----- file edits -----------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="the executable bit is a POSIX permission")
def test_editing_an_executable_script_keeps_it_executable(tmp_path):
    script = tmp_path / "run.sh"
    script.write_text("#!/bin/sh\necho one\n", encoding="utf-8")
    script.chmod(0o755)
    Workspace(tmp_path).edit_text("run.sh", "echo one", "echo two")
    assert os.stat(script).st_mode & stat.S_IXUSR


def test_a_failed_write_leaves_no_temp_file(tmp_path, monkeypatch):
    from pcoder.tools import workspace as wsmod

    def boom(self, target):
        raise OSError("disk full")

    monkeypatch.setattr(wsmod.Path, "replace", boom)
    with pytest.raises(OSError):
        Workspace(tmp_path).write_text("a.txt", "x")
    assert not list(tmp_path.glob("*.pcoder-tmp"))


def test_whitespace_tolerant_edit_keeps_a_missing_final_newline(tmp_path):
    (tmp_path / "f.py").write_bytes(b"def f():\n    return 1")  # no newline at the end
    Workspace(tmp_path).edit_text("f.py", "  return 1", "  return 2")  # indentation differs: fuzzy path
    assert (tmp_path / "f.py").read_bytes() == b"def f():\n    return 2"


def test_whitespace_tolerant_edit_in_the_middle_keeps_following_lines(tmp_path):
    (tmp_path / "f.py").write_bytes(b"a = 1\n  b = 2\nc = 3\n")
    Workspace(tmp_path).edit_text("f.py", "b = 2", "b = 20")
    assert (tmp_path / "f.py").read_bytes() == b"a = 1\n  b = 20\nc = 3\n"


def test_text_search_without_ripgrep_matches_path_globs(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("needle = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("needle = 2\n", encoding="utf-8")
    monkeypatch.setattr("pcoder.tools.workspace.shutil.which", lambda name: None)
    ws = Workspace(tmp_path)
    assert ws.search("needle", "src/*.py") == "src/a.py:1: needle = 1"
    assert set(ws.search("needle", "*.py").splitlines()) == {"src/a.py:1: needle = 1", "b.py:1: needle = 2"}


# ----- token counting ------------------------------------------------------------------------


def test_approximate_counts_never_wait_and_are_not_cached(monkeypatch):
    est = tokens.TokenEstimator()
    monkeypatch.setattr(tokens, "_encoder", lambda wait: None)  # as if still loading
    approx = est.count("hello world, this is a test", approximate_ok=True)
    assert approx > 0
    assert "hello world, this is a test" not in est._text_cache
    monkeypatch.undo()
    assert est.count("hello world, this is a test") == est.count("hello world, this is a test")


def test_tool_schema_count_is_reused_while_the_schemas_stay_the_same():
    est = tokens.TokenEstimator()
    schema = {"name": "t", "description": "d" * 300, "parameters": {"type": "object", "properties": {}}}
    specs = [{"type": "function", "function": schema}]
    first = est.raw_tools(specs)
    calls = []
    original = est.count
    est.count = lambda *a, **k: calls.append(1) or original(*a, **k)  # type: ignore[method-assign]
    assert est.raw_tools([{"type": "function", "function": schema}]) == first  # new list, same schema
    assert calls == []
    other = {**schema, "name": "u"}
    est.raw_tools([{"type": "function", "function": other}])
    assert calls == [1]


# ----- code index ----------------------------------------------------------------------------


def test_index_skips_rescans_until_something_changes(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("def alpha():\n    pass\n", encoding="utf-8")
    index = CodeIndex(tmp_path, tmp_path / "idx", min_refresh_interval=60)
    index.refresh()
    scans = []
    original = index._scan
    monkeypatch.setattr(index, "_scan", lambda: scans.append(1) or original())
    index.find_definition("alpha")
    index.search_symbols("alp")
    assert scans == []  # nothing reported changed and the last scan is recent
    (tmp_path / "b.py").write_text("def beta():\n    pass\n", encoding="utf-8")
    index.mark_dirty()
    assert index.find_definition("beta")[0].path == "b.py"
    assert scans == [1]


def test_agent_edits_mark_the_index_dirty_through_the_workspace(tmp_path):
    ws = Workspace(tmp_path)
    index = CodeIndex(tmp_path, tmp_path / "idx", min_refresh_interval=60)
    ws.on_change.append(lambda _rel: index.mark_dirty())
    ws.write_text("m.py", "def first():\n    pass\n")
    assert index.find_definition("first")
    ws.write_text("m.py", "def second():\n    pass\n")  # within the interval, but written by the agent
    assert index.find_definition("second") and not index.find_definition("first")


def test_cached_symbols_are_copies_so_scores_never_leak_between_queries(tmp_path):
    (tmp_path / "a.py").write_text("def parse_config():\n    pass\n\ndef parse_args():\n    pass\n",
                                   encoding="utf-8")
    index = CodeIndex(tmp_path, tmp_path / "idx")
    first = index.search_symbols("parse_config")
    first[0].score = -999
    again = index.search_symbols("parse_config")
    assert again[0].score != -999


def test_keyword_model_is_rebuilt_only_when_the_index_changes(tmp_path):
    (tmp_path / "a.py").write_text("def retry_with_backoff():\n    pass\n", encoding="utf-8")
    index = CodeIndex(tmp_path, tmp_path / "idx")
    index.refresh()
    model = index.keyword_model()
    assert index.keyword_model() is model
    (tmp_path / "b.py").write_text("def other():\n    pass\n", encoding="utf-8")
    index.refresh()
    assert index.keyword_model() is not model
    assert index.find_code("backoff")[0].symbol.name == "retry_with_backoff"


# ----- streaming display caches --------------------------------------------------------------

SAMPLE = ("# Title\n\nFirst paragraph with **bold** text.\n\n- one\n- two with `code`\n\n"
          "Third paragraph that is **long and still being written") * 2


def test_streamed_prose_cache_renders_exactly_like_a_full_render():
    from types import SimpleNamespace

    from rich.text import Text

    from pcoder.ui_blocks import ProseView

    view = SimpleNamespace(_done_source="", _done_text=Text())  # the widget's cache, without an app
    for end in range(0, len(SAMPLE) + 1, 3):
        prefix = SAMPLE[:end]
        got = ProseView._markdown(view, prefix, True).plain  # type: ignore[arg-type]
        assert got == render_markdown(prefix, streaming=True).plain, end


def test_streamed_code_reuses_highlighting_for_finished_lines():
    from pcoder.ui_blocks import CodeBlock, highlight_lines

    block = CodeBlock("", lang="python")
    code = "def f(x):\n    return x + 1\n\nclass A:\n    pass\n"
    for end in range(1, len(code) + 1):
        lines = code[:end].split("\n")
        shown = block._highlight(lines)
        assert [t.plain for t in shown] == lines
        if len(lines) > 1:
            full = highlight_lines("\n".join(lines), "python")
            assert [t.spans for t in shown[:-1]] == [t.spans for t in full[:-1]]


# ----- model stream is closed when abandoned ---------------------------------------------------


async def test_an_abandoned_model_stream_is_closed():
    from pcoder.config import LLMConfig
    from pcoder.provider.openai_compat import OpenAICompatAdapter

    closed = []

    class FakeStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            await asyncio.sleep(0)
            return type("Chunk", (), {"usage": None, "choices": []})()

        async def close(self):
            closed.append(True)

    class FakeCompletions:
        async def create(self, **kw):
            return FakeStream()

    client = type("C", (), {"chat": type("Chat", (), {"completions": FakeCompletions()})()})()
    adapter = OpenAICompatAdapter(LLMConfig("openai_compat", "http://x", "k", "m", 1000, 100), client=client)
    gen = adapter.stream_chat([{"role": "user", "content": "hi"}], None, max_tokens=10)
    await gen.__anext__()
    await gen.aclose()  # the caller stops reading (Esc, a timeout, an error)
    assert closed == [True]


# ----- background job logs are read from the end ------------------------------------------------


def test_job_output_reads_only_the_end_of_a_big_log(tmp_path):
    from pcoder.jobs import JobManager

    jobs = JobManager(tmp_path, tmp_path / "jobs")
    try:
        job = jobs.start(f'"{sys.executable}" -c "print(1)"')
        for _ in range(100):
            jobs.poll()
            if job.status != "running":
                break
            time.sleep(0.05)
        job.log_path.write_bytes(b"x" * 5_000_000 + b"\nlast line\n")
        out = jobs.output(job.id, lines=1)
        assert out.endswith("last line")
    finally:
        jobs.close()


# ----- language servers: a quick installed check ------------------------------------------------


def test_checking_installed_language_servers_starts_no_process(tmp_path, monkeypatch):
    from pcoder import lsp

    monkeypatch.setattr(lsp, "_tsc_major", lambda exe: pytest.fail("installed() must not run tsc"))
    monkeypatch.setattr(lsp, "which", lambda name: f"/bin/{name}" if name in ("tsc", "gopls") else None)
    found = lsp.LspManager(tmp_path, tmp_path / "none.json").installed()
    assert found.get("go") == "/bin/gopls" and found.get("typescript") == "/bin/tsc"


def test_project_symbol_search_never_walks_node_modules(tmp_path, monkeypatch):
    from pcoder import lsp
    from pcoder.tools.lsptools import LspTools

    deep = tmp_path / "node_modules" / "pkg"
    deep.mkdir(parents=True)
    (deep / "index.js").write_text("x", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.ts").write_text("x", encoding="utf-8")
    monkeypatch.setattr(lsp, "which", lambda name: "/bin/tsc" if name == "tsc" else None)
    tools = LspTools(Workspace(tmp_path), lsp.LspManager(tmp_path, tmp_path / "none.json"))
    assert tools._any_source() == tmp_path / "src" / "app.ts"


# ----- widgets must not shadow Textual's own private methods ------------------------------------


def test_no_widget_overrides_a_textual_private_method_by_accident():
    import pcoder.ui_blocks as blocks
    import pcoder.ui_tui as tui

    allowed = {"_on_key"}  # PromptBox deliberately handles keys before TextArea
    clashes = []
    for module in (blocks, tui):
        for name, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ != module.__name__:
                continue
            textual_bases = [c for c in cls.__mro__[1:] if c.__module__.startswith("textual")]
            for attr, value in vars(cls).items():
                is_method = inspect.isfunction(value) or isinstance(value, property)
                private = attr.startswith("_") and not attr.startswith("__") and attr not in allowed
                if is_method and private and any(attr in vars(base) for base in textual_bases):
                    clashes.append(f"{name}.{attr}")
    assert not clashes, f"these names shadow Textual internals: {clashes}"


def test_the_tokenizer_starts_loading_when_a_runtime_is_built():
    assert Path(tokens.__file__).is_file()
    tokens.preload()
    assert tokens._started
