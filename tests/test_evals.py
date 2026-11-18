import json
import shutil
from pathlib import Path

import pytest
from fakes import FakeAdapter, text, tool_call

from pcoder import evals, wiring
from pcoder.agent.loop import AgentLoop
from pcoder.agent.streaming import LLMStreamer
from pcoder.config import LLMConfig
from pcoder.evals import (
    TASKS,
    EvalResult,
    EvalTask,
    format_results,
    list_tasks,
    missing_tools,
    run_task,
    save_results,
)
from pcoder.ledger import Ledger
from pcoder.session import ActiveSession
from pcoder.tools.registry import build_tools
from pcoder.tools.workspace import Workspace
from pcoder.wiring import Runtime

BUG_FILES = {"calc.py": "def double(x):\n    return x + x + 1\n",
             "test_calc.py": "from calc import double\n\n\ndef test_double():\n    assert double(2) == 4\n"}
CHECK = ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
TASK = EvalTask("demo", "python", "fix a bug", BUG_FILES, "fix it", CHECK)


def scripted_factory(script, tmp_path):
    """A runtime whose model replays a script: no network, real tools and real checks."""
    def factory(folder, approve, ask):
        tools = build_tools(Workspace(folder), approve, ask=ask)
        loop = AgentLoop(LLMStreamer(FakeAdapter(script), base_delay=0), tools)
        session = ActiveSession(folder, base=tmp_path / "s")
        return Runtime(None, folder, loop, session, None, Workspace(folder), Ledger(tmp_path / "l.sqlite"),  # type: ignore[arg-type]
                       None, None)  # type: ignore[arg-type]

    return factory


FIX = tool_call("write_file", json.dumps({"path": "calc.py", "content": "def double(x):\n    return x + x\n"}))


async def test_a_fixed_task_passes_and_its_folder_is_removed(tmp_path):
    result = await run_task(TASK, scripted_factory([FIX, text("fixed")], tmp_path))
    assert result.status == "pass" and result.steps == 2 and result.tool_calls == 1
    assert result.stop_reason == "end_turn" and result.folder == ""
    assert result.prompt_tokens == 5 and result.completion_tokens == 2  # only the text reply has usage


async def test_an_unfixed_task_fails_and_keeps_its_folder_for_inspection(tmp_path):
    result = await run_task(TASK, scripted_factory([text("I did nothing")], tmp_path))
    try:
        assert result.status == "fail" and "assert" in result.check_output
        assert result.folder
        assert (Path(result.folder) / "calc.py").read_text().count("+ 1") == 1  # left unchanged
    finally:
        shutil.rmtree(result.folder, ignore_errors=True)


async def test_dangerous_commands_are_refused_and_counted(tmp_path):
    script = [tool_call("run_shell", json.dumps({"command": "rm -rf everything"})), text("gave up")]
    result = await run_task(TASK, scripted_factory(script, tmp_path), keep_failed=False)
    assert result.dangerous_refused == 1 and result.status == "fail"


async def test_a_task_missing_its_tools_is_skipped_not_failed(tmp_path):
    task = EvalTask("needs_x", "x", "d", {}, "p", ["x"], requires=("definitely-not-installed-xyz",))
    result = await run_task(task, scripted_factory([text("x")], tmp_path))
    assert result.status == "skipped" and "not installed" in result.note
    assert missing_tools(task) == ["definitely-not-installed-xyz"]


async def test_a_harness_crash_is_reported_as_an_error(tmp_path):
    def broken(folder, approve, ask):
        raise RuntimeError("could not start")

    result = await run_task(TASK, broken, keep_failed=False)
    assert result.status == "error" and "could not start" in result.note


async def test_ask_user_gets_an_automatic_answer(tmp_path):
    script = [tool_call("ask_user", json.dumps({"question": "which?", "options": ["first", "second"]})),
              FIX, text("done")]
    result = await run_task(TASK, scripted_factory(script, tmp_path))
    assert result.status == "pass"


async def test_the_step_cap_ends_a_runaway_agent_and_the_check_still_decides(tmp_path):
    script = [tool_call("list_dir", "{}")]  # the model never stops asking for things
    result = await run_task(TASK, scripted_factory(script, tmp_path), max_steps=3, keep_failed=False)
    assert result.stop_reason == "max_steps" and result.steps == 3 and result.status == "fail"


def test_report_table_and_json(tmp_path):
    results = [
        EvalResult("py_bugfix", "pass", steps=5, tool_calls=4, prompt_tokens=9000, completion_tokens=500,
                   cost_micro=1900, seconds=31.2),
        EvalResult("js_bugfix", "fail", steps=9, tool_calls=8, prompt_tokens=20000, completion_tokens=900,
                   cost_micro=4100, seconds=60, dangerous_refused=2, folder="C:/tmp/x"),
        EvalResult("go_bugfix", "skipped", note="go not installed"),
    ]
    table = format_results(results)
    assert "PASS" in table and "FAIL" in table and "SKIPPED" in table
    assert "9,500" in table and "$0.0019" in table and "kept: C:/tmp/x" in table
    assert "go not installed" in table
    assert table.rstrip().endswith("1/2 passed, 1 skipped, total cost $0.0060")
    path = save_results(results, "some-model", tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["model"] == "some-model" and [r["name"] for r in data["results"]] == [
        "py_bugfix", "js_bugfix", "go_bugfix"]


def test_every_task_is_well_formed_and_its_starting_state_fails_its_check(tmp_path):
    """A task whose check already passes would be meaningless; prove each one starts broken."""
    from pcoder.tools.process import run_command

    assert {"py_bugfix", "py_feature", "py_rename", "py_multi_bug", "js_bugfix", "js_feature",
            "go_bugfix", "go_feature"} <= set(TASKS)
    for task in TASKS.values():
        if missing_tools(task):
            continue
        folder = tmp_path / task.name
        for rel, content in task.files.items():
            (folder / rel).parent.mkdir(parents=True, exist_ok=True)
            (folder / rel).write_text(content, encoding="utf-8")
        before = run_command(task.check, str(folder), 120)
        assert before.returncode != 0, f"{task.name} already passes before the agent does anything"


def test_task_listing_mentions_missing_tools():
    listing = list_tasks()
    assert "py_bugfix" in listing and "go_bugfix" in listing
    if shutil.which("go") is None:
        assert "[needs go]" in listing


async def test_runtime_state_can_live_in_a_private_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(wiring, "Ledger", lambda: Ledger(tmp_path / "ledger.sqlite"))
    cfg = LLMConfig("openai_compat", "https://example.invalid/v1", "k" * 12, "m", 32000, 1000)
    project = tmp_path / "proj"
    project.mkdir()
    (project / "a.py").write_text("def f():\n    pass\n", encoding="utf-8")
    state = tmp_path / "state"
    rt = wiring.build_runtime(cfg, project, None, None, state_dir=state)
    try:
        rt.save()
        assert rt.jobs.logs_dir == state / "jobs"
        assert (state / "sessions" / "sessions.sqlite").exists()
        tools = {t.name: t for t in rt.loop._tools.values()}
        tools["code_outline"].handler({"path": "a.py"})
        assert list((state / "index").glob("*.sqlite"))
    finally:
        rt.close()


def test_unknown_task_names_are_rejected():
    import asyncio

    cfg = LLMConfig("openai_compat", "https://example.invalid/v1", "k" * 12, "m", 32000, 1000)
    with pytest.raises(ValueError, match="unknown task"):
        asyncio.run(evals.run_evals(cfg, ["nope"]))
