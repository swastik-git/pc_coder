"""Run external commands safely: no stdin, a hard timeout, and the whole process tree is
killed on timeout or on user cancellation (a plain subprocess timeout leaves child processes
such as test runners running).

Output is read as it arrives and only the last MAX_STREAM_CHARS of each stream are kept, so a
command that prints gigabytes (a runaway loop, `yes`, a huge log) cannot exhaust memory."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import IO, Any

MAX_STREAM_CHARS = 200_000  # keep the last 200 KB of any stream
POLL_SECONDS = 0.2
READ_CHUNK = 8192
DRAIN_SECONDS = 5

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


def _kill_tree(proc: subprocess.Popen[Any]) -> None:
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


class _TailReader:
    """Reads a stream in a thread and keeps only its last `limit` characters."""

    def __init__(self, stream: IO[str] | None, limit: int = MAX_STREAM_CHARS) -> None:
        self._limit = limit
        self._chunks: deque[str] = deque()
        self._size = 0
        self.dropped = 0
        self._thread: threading.Thread | None = None
        if stream is not None:
            self._thread = threading.Thread(target=self._read, args=(stream,), daemon=True)
            self._thread.start()

    def _read(self, stream: IO[str]) -> None:
        try:
            for chunk in iter(lambda: stream.read(READ_CHUNK), ""):
                self._chunks.append(chunk)
                self._size += len(chunk)
                while self._size - len(self._chunks[0]) >= self._limit:
                    old = self._chunks.popleft()
                    self._size -= len(old)
                    self.dropped += len(old)
        except (OSError, ValueError):
            pass  # the stream was closed because the process was killed

    def text(self, wait: float = DRAIN_SECONDS) -> str:
        if self._thread is not None:
            self._thread.join(wait)
        joined = "".join(self._chunks)
        if len(joined) > self._limit:
            self.dropped += len(joined) - self._limit
            joined = joined[-self._limit:]
        if self.dropped:
            return f"[... {self.dropped:,} earlier characters not kept ...]\n{joined}"
        return joined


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

    out, err = _TailReader(proc.stdout), _TailReader(proc.stderr)
    deadline = time.monotonic() + timeout
    stopped: str | None = None
    while True:
        try:
            proc.wait(timeout=POLL_SECONDS)
            break
        except subprocess.TimeoutExpired:
            if CANCEL.is_set():
                stopped = "cancelled"
            elif time.monotonic() >= deadline:
                stopped = "timed_out"
            if stopped:
                _kill_tree(proc)
                try:
                    proc.wait(timeout=DRAIN_SECONDS)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
    result = CommandResult(None if stopped else proc.returncode, out.text(), err.text(),
                           timed_out=stopped == "timed_out", cancelled=stopped == "cancelled")
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            stream.close()
    return result
