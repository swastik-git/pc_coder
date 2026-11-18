import shutil
import subprocess

import pytest
from fakes import FakeAdapter, text

from pcoder.agent.loop import AgentLoop
from pcoder.agent.streaming import LLMStreamer
from pcoder.ledger import Ledger
from pcoder.tools import git
from pcoder.tools.testing import pytest_summary
from pcoder.tools.todo import TodoStore
from pcoder.tools.workspace import Workspace, WorkspaceError


def test_find_files_by_glob_and_skips_secrets_and_vendor_dirs(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("x", encoding="utf-8")
    (tmp_path / "README.md").write_text("x", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "lib.py").write_text("x", encoding="utf-8")
    ws = Workspace(tmp_path)
    assert ws.find_files("*.py").splitlines() == ["src/app.py"]
    assert "README.md" in ws.find_files("*")
    assert ".env" not in ws.find_files("*")
    assert "lib.py" not in ws.find_files("*.py")


def test_todo_store_validates_and_persists(tmp_path):
    path = tmp_path / "t.json"
    store = TodoStore(path)
    assert store.read() == "(no todos)"
    store.write([{"text": "read code", "status": "done"}, {"text": "fix bug", "status": "in_progress"}])
    assert TodoStore(path).read() == "[x] read code\n[~] fix bug"
    with pytest.raises(ValueError, match="invalid status"):
        store.write([{"text": "x", "status": "maybe"}])


def test_pytest_summary_line():
    out = "....F\n=== FAILURES ===\n1 failed, 4 passed in 0.12s\n"
    assert pytest_summary(out) == "1 failed, 4 passed in 0.12s"
    assert pytest_summary("no tests here") == ""


def test_ledger_sums_today_and_month(tmp_path):
    ledger = Ledger(tmp_path / "l.sqlite")
    ledger.record("/p", "m", 100, 50)
    ledger.record("/p", "m", 10, 5)
    assert ledger.spent_today() == 165
    assert ledger.spent_this_month() == 165
    ledger.close()


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


@needs_git
def test_git_tools_on_a_real_repo(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
                    "--allow-empty", "-m", "first commit"], cwd=tmp_path, check=True)
    (tmp_path / "a.py").write_text("print(1)\n", encoding="utf-8")
    ws = Workspace(tmp_path)
    assert "a.py" in git.status(ws)
    assert "first commit" in git.log(ws)
    subprocess.run(["git", "add", "a.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
                    "-m", "add a"], cwd=tmp_path, check=True)
    assert "add a" in git.log(ws, path="a.py")
    assert "print(1)" in git.blame(ws, "a.py")


def test_git_refuses_paths_outside_workspace(tmp_path):
    with pytest.raises(WorkspaceError):
        git.blame(Workspace(tmp_path), "../secret.txt")


async def test_compaction_replaces_old_messages_and_archives_them():
    archived = []
    # script: first call is the summary request, second is the real answer
    adapter = FakeAdapter([text("## Goal\nfix the bug"), text("done")])
    loop = AgentLoop(
        LLMStreamer(adapter, base_delay=0), context_limit=200, on_compact=archived.append
    )
    for i in range(12):
        loop.messages.append({"role": "user", "content": f"old message number {i} " * 10})
        loop.messages.append({"role": "assistant", "content": f"reply {i} " * 10})
    before = len(loop.messages)
    note = await loop._compact()
    assert note.startswith("summarised")
    assert len(loop.messages) < before
    assert "fix the bug" in loop.messages[1]["content"]
    assert archived and archived[0]  # the removed messages were handed to the archive hook
    # the kept tail never starts with an orphaned tool result
    assert loop.messages[2]["role"] != "tool"
