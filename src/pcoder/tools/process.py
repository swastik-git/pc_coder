"""Run external commands safely: no stdin, a hard timeout, and the whole process tree is
killed on timeout or on user cancellation (a plain subprocess timeout leaves child processes
such as test runners running)."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

MAX_STREAM_CHARS = 200_000  # keep the last 200 KB of any stream
POLL_SECONDS = 0.2

# Set by the UI when the user presses Esc or Ctrl+C; running commands notice within 0.2 s.
CANCEL = threading.Event()


@dataclass
class CommandResult:
    returncode: int | None  # None when the command timed out or was cancelled
    stdout: str
    stderr: str
    timed_out: bool = False
    cancelled: bool = False

    @property
    def output(self) -> str:
        if self.stderr.strip():
            return f"{self.stdout}\n[stderr]\n{self.stderr}" if self.stdout.strip() else self.stderr
        return self.stdout


def _kill_tree(proc: subprocess.Popen[str]) -> None:
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                capture_output=True, check=False, timeout=15,
            )
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        proc.kill()


def _drain(proc: subprocess.Popen[str]) -> tuple[str, str]:
    try:
        out, err = proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        return "", ""
    return out or "", err or ""


def run_command(
    command: str | list[str], cwd: str, timeout: float, *, shell: bool = False
) -> CommandResult:
    """Run a command. With shell=False the first item is resolved on PATH; a missing program
    gives returncode 127 and an explanatory stderr instead of raising."""
    args: str | list[str] = command
    if not shell:
        assert isinstance(command, list)
        exe = shutil.which(command[0])
        if exe is None:
            return CommandResult(127, "", f"command not found: {command[0]}")
        args = [exe, *command[1:]]
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(
            args, cwd=cwd, shell=shell, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", **kwargs,
        )
    except OSError as exc:
        return CommandResult(127, "", f"could not start command: {exc}")

    deadline = time.monotonic() + timeout
    while True:
        try:
            out, err = proc.communicate(timeout=POLL_SECONDS)
            return CommandResult(proc.returncode, out[-MAX_STREAM_CHARS:], err[-MAX_STREAM_CHARS:])
        except subprocess.TimeoutExpired:
            if CANCEL.is_set():
                _kill_tree(proc)
                out, err = _drain(proc)
                return CommandResult(None, out[-MAX_STREAM_CHARS:], err[-MAX_STREAM_CHARS:],
                                     cancelled=True)
            if time.monotonic() >= deadline:
                _kill_tree(proc)
                out, err = _drain(proc)
                return CommandResult(None, out[-MAX_STREAM_CHARS:], err[-MAX_STREAM_CHARS:],
                                     timed_out=True)
