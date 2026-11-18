import os
import sys
import time

import pytest
from fakes import FakeAdapter, text

from pcoder import jobs as jobs_module
from pcoder.agent.loop import AgentLoop
from pcoder.agent.streaming import LLMStreamer
from pcoder.jobs import MAX_RUNNING, JobError, JobManager
from pcoder.tools.registry import READ_ONLY_TOOLS, build_tools
from pcoder.tools.workspace import Workspace
from pcoder.ui_tui import PcoderApp, PromptBox

PY = sys.executable.replace("\\", "/")


def quick(code):
    return f'"{PY}" -c "{code}"'


def wait_until(predicate, seconds=15.0):
    end = time.time() + seconds
    while time.time() < end:
        if predicate():
            return True
        time.sleep(0.1)
    return False


@pytest.fixture
def manager(tmp_path):
    m = JobManager(tmp_path, tmp_path / "logs")
    yield m
    m.close()


def test_job_runs_to_completion_with_output_and_a_notice(manager):
    news = manager.subscribe()
    job = manager.start(quick("print('hello from job')"))
    assert job.id == "j1" and job.status == "running"
    assert wait_until(lambda: manager.list()[0].status == "done")
    assert "hello from job" in manager.output("j1")
    notes = news()
    assert len(notes) == 1 and "j1" in notes[0] and "finished (exit 0)" in notes[0]
    assert news() == []  # each notice is delivered once per subscriber


def test_failed_job_reports_its_exit_code(manager):
    news = manager.subscribe()
    manager.start(quick("import sys; print('boom'); sys.exit(3)"))
    assert wait_until(lambda: manager.list()[0].status == "failed")
    assert manager.list()[0].returncode == 3
    assert "failed (exit 3)" in news()[0]
    assert "boom" in manager.output("j1")


def test_stopping_kills_the_job_and_its_children(manager, tmp_path):
    marker = tmp_path / "child_alive.txt"
    (tmp_path / "child.py").write_text(
        "import time, pathlib\ntime.sleep(3)\n"
        f"pathlib.Path(r'{marker}').write_text('alive')\n", encoding="utf-8")
    (tmp_path / "parent.py").write_text(
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, 'child.py'])\n"
        "time.sleep(60)\n", encoding="utf-8")
    manager.start(f'"{PY}" parent.py')
    time.sleep(1.0)  # both processes are running now
    start = time.time()
    assert manager.stop("j1") == "stopped j1"
    assert time.time() - start < 15
    assert manager.list()[0].status == "stopped"
    assert "not running" in manager.stop("j1")
    time.sleep(4)  # long enough for a surviving child to write its marker
    assert not marker.exists()  # the child process did not survive


def test_jobs_past_their_deadline_are_stopped(manager):
    news = manager.subscribe()
    manager.start(quick("import time; time.sleep(60)"), timeout=1.0)
    assert wait_until(lambda: manager.list()[0].status == "timed_out", 20)
    assert "ran out of time" in news()[0]


def test_only_a_few_jobs_may_run_at_once(manager):
    for _ in range(MAX_RUNNING):
        manager.start(quick("import time; time.sleep(30)"))
    with pytest.raises(JobError, match="already running"):
        manager.start(quick("print(1)"))
    manager.stop("j1")
    manager.start(quick("print(1)"))  # a slot is free again


def test_unknown_job_and_silent_job_messages(manager):
    with pytest.raises(JobError, match="no job 'j9'"):
        manager.output("j9")
    manager.start(quick("import time; time.sleep(30)"))
    assert "(no output yet)" in manager.output("j1")


def test_each_subscriber_gets_its_own_copy_and_new_ones_skip_old_news(manager):
    first, second = manager.subscribe(), manager.subscribe()
    manager.start(quick("print(1)"))
    assert wait_until(lambda: manager.list()[0].status == "done")
    assert len(first()) == 1 and len(second()) == 1
    late = manager.subscribe()
    assert late() == []


def test_closing_stops_every_running_job(tmp_path):
    m = JobManager(tmp_path, tmp_path / "logs")
    m.start(quick("import time; time.sleep(60)"))
    m.start(quick("import time; time.sleep(60)"))
    m.close()
    assert {j.status for j in m.list()} == {"stopped"}


def test_old_logs_are_removed(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    old, fresh = logs / "j1-1.log", logs / "j2-2.log"
    old.write_text("x")
    fresh.write_text("y")
    long_ago = time.time() - (jobs_module.LOG_RETENTION_DAYS + 1) * 86400
    os.utime(old, (long_ago, long_ago))
    JobManager(tmp_path, logs).close()
    assert not old.exists() and fresh.exists()


def test_describe_lists_jobs(manager):
    assert manager.describe() == "no background jobs"
    manager.start(quick("import time; time.sleep(30)"))
    assert "j1" in manager.describe() and "running" in manager.describe()


# ---------- tools ----------

@pytest.fixture
def tools(tmp_path):
    asked = []

    async def approve(command, tier, reason):
        asked.append((command, tier))
        return tier != "danger"  # deny dangerous ones

    m = JobManager(tmp_path, tmp_path / "logs")
    built = {t.name: t for t in build_tools(Workspace(tmp_path), approve, jobs=m)}
    built["_asked"] = asked  # type: ignore[assignment]
    yield built, m
    m.close()


async def test_run_background_tool_asks_only_for_dangerous_commands(tools):
    built, m = tools
    out = await built["run_background"].handler({"command": quick("import time; time.sleep(20)")})
    assert out.startswith("started j1") and "job_output j1" in out
    assert built["_asked"] == []  # an ordinary command runs without asking
    denied = await built["run_background"].handler({"command": "echo rm everything"})
    assert "denied by user" in denied and len(m.list()) == 1
    assert "refused" in await built["run_background"].handler({"command": "sudo something"})


async def test_job_tools_round_trip(tools):
    built, m = tools
    await built["run_background"].handler({"command": quick("print('tool output')")})
    assert wait_until(lambda: m.list()[0].status == "done")
    assert "j1" in built["list_jobs"].handler({}) and "done" in built["list_jobs"].handler({})
    assert "tool output" in built["job_output"].handler({"id": "j1", "lines": 5})
    assert built["job_output"].handler({"id": "zz"}).startswith("Error: no job 'zz'")
    assert built["stop_job"].handler({"id": "zz"}).startswith("Error:")
    assert "not running" in built["stop_job"].handler({"id": "j1"})
    out = await built["run_background"].handler({"command": quick("print(1)"), "timeout_minutes": 0.5})
    assert out.startswith("started j2")


def test_job_tools_exist_and_plan_mode_allows_only_the_reading_ones(tools):
    built, _ = tools
    assert {"run_background", "list_jobs", "job_output", "stop_job"} <= set(built)
    assert {"list_jobs", "job_output"} <= READ_ONLY_TOOLS
    assert not {"run_background", "stop_job"} & READ_ONLY_TOOLS


def test_without_a_manager_the_job_tools_are_absent(tmp_path):
    assert "run_background" not in {t.name for t in build_tools(Workspace(tmp_path), lambda c, t, r: None)}


# ---------- the agent loop and the interface ----------

async def test_finished_jobs_are_reported_to_the_model_before_its_next_step(manager):
    drain = manager.subscribe()
    manager.start(quick("print('built')"))
    assert wait_until(lambda: manager.list()[0].status == "done")
    loop = AgentLoop(LLMStreamer(FakeAdapter([text("noted")]), base_delay=0), notices=drain)
    events = [e async for e in loop.run("what is going on?")]
    assert any(e["type"] == "job_notice" and "j1" in e["text"] for e in events)
    assert any("background job j1" in str(m["content"]) for m in loop.messages if m["role"] == "user")


async def test_full_screen_shows_job_notices_status_and_commands(tmp_path):
    m = JobManager(tmp_path, tmp_path / "logs")

    def make_loop(approve, ask):
        return AgentLoop(LLMStreamer(FakeAdapter([text("ok")]), base_delay=0), [])

    app = PcoderApp(make_loop, model_label="M", root=tmp_path, session_budget=1, daily_budget=1)
    app.set_jobs(m)
    async with app.run_test(size=(120, 40)) as pilot:
        m.start(quick("import time; time.sleep(30)"))
        await pilot.pause(0.6)
        assert "1 job" in app.status_text()
        app.query_one(PromptBox).text = "/jobs"
        await pilot.press("enter")
        await pilot.pause(0.3)
        assert any("j1" in line and "running" in line for line in app.plain_log)
        app.query_one(PromptBox).text = "/jobs stop j1"
        await pilot.press("enter")
        await pilot.pause(0.8)
        assert any("stopped j1" in line for line in app.plain_log)
        assert any("background job j1" in line and "was stopped" in line for line in app.plain_log)
        assert "1 job" not in app.status_text()  # nothing is running any more
    m.close()
