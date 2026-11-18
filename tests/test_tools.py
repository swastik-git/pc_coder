import pytest

from pcoder.tools.registry import build_tools
from pcoder.tools.workspace import Workspace, WorkspaceError, cap_output


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")
    return Workspace(tmp_path)


def test_rejects_paths_outside_root(ws):
    for bad in ("../x.txt", "..\\x.txt", "/etc/passwd", "C:/Windows/win.ini"):
        with pytest.raises(WorkspaceError):
            ws.resolve(bad)


def test_denies_secret_files(ws):
    with pytest.raises(WorkspaceError):
        ws.read_text(".env")
    assert ".env" not in ws.search("SECRET")


def test_edit_requires_unique_exact_match(ws):
    assert "edited" in ws.edit_text("a.py", "return 1", "return 2")
    assert "return 2" in ws.read_text("a.py")
    with pytest.raises(WorkspaceError, match="not found"):
        ws.edit_text("a.py", "nope", "x")
    ws.write_text("b.txt", "x\nx\n")
    with pytest.raises(WorkspaceError, match="2 places"):
        ws.edit_text("b.txt", "x", "y")


def test_write_creates_dirs_and_search_finds(ws):
    ws.write_text("pkg/m.py", "needle = 1\n")
    assert "pkg/m.py:1" in ws.search("needle", "*.py")


def test_cap_output_keeps_head_and_tail():
    out = cap_output("A" * 100 + "B" * 100, limit=20)
    assert out.startswith("A") and out.endswith("B") and "omitted" in out


def _tool(ws, name, approve):
    return next(t for t in build_tools(ws, approve) if t.name == name)


async def test_shell_refuses_sudo_without_asking(ws):
    asked = []

    async def approve(cmd, tier, reason):
        asked.append(cmd)
        return True

    out = await _tool(ws, "run_shell", approve).handler({"command": "echo hi; sudo rm -rf /"})
    assert "refused" in out and not asked


async def test_shell_denied_and_approved(ws):
    async def no(cmd, tier, reason):
        return False

    async def yes(cmd, tier, reason):
        return True

    # "rm" makes this a dangerous command, so it asks; echo runs safely on every platform
    cmd = {"command": "echo rm 7"}
    assert "denied" in await _tool(ws, "run_shell", no).handler(cmd)
    out = await _tool(ws, "run_shell", yes).handler(cmd)
    assert "[exit 0]" in out and "7" in out
