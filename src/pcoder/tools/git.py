"""Read-only git tools. Arguments are passed as argv lists, never through a shell."""

from __future__ import annotations

from pcoder.tools.process import run_command
from pcoder.tools.workspace import Workspace, cap_output

GIT_TIMEOUT = 60


def _git(ws: Workspace, args: list[str]) -> str:
    res = run_command(["git", "--no-pager", *args], str(ws.root), GIT_TIMEOUT)
    if res.timed_out:
        return f"git timed out after {GIT_TIMEOUT}s"
    if res.returncode == 127:
        return "git is not installed or not on PATH"
    if res.returncode != 0:
        return f"git error (exit {res.returncode}):\n{(res.stderr or res.stdout).strip()}"
    return cap_output(res.stdout.rstrip() or "(no output)")


def status(ws: Workspace) -> str:
    return _git(ws, ["status", "--short", "--branch"])


def diff(ws: Workspace, path: str | None = None) -> str:
    args = ["diff", "--stat", "-p"]
    if path:
        args += ["--", ws.rel(ws.resolve(path))]
    return _git(ws, args)


def log(ws: Workspace, count: int = 20, path: str | None = None) -> str:
    count = max(1, min(int(count), 100))
    args = ["log", f"-n{count}", "--oneline", "--decorate"]
    if path:
        args += ["--", ws.rel(ws.resolve(path))]
    return _git(ws, args)


def blame(ws: Workspace, path: str, start: int | None = None, end: int | None = None) -> str:
    target = ws.rel(ws.resolve(path))
    args = ["blame", "--date=short"]
    if start and end:
        args.append(f"-L{int(start)},{int(end)}")
    args.append(target)
    return _git(ws, args)
