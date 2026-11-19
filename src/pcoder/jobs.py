"""Background jobs: long-running commands (dev servers, watchers, slow test suites).

Output goes to a log file, so nothing blocks and nothing fills memory. Finished jobs produce
a notice that the agent and the interface each receive once. Every job has a deadline and all
of them are stopped when pcoder exits.
"""

from __future__ import annotations

import atexit
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from pcoder.tools.process import _kill_tree
from pcoder.tools.workspace import cap_output

JOBS_DIR = Path.home() / ".pcoder" / "jobs"
MAX_RUNNING = 4
DEFAULT_TIMEOUT = 30 * 60
MAX_TIMEOUT = 2 * 60 * 60
LOG_RETENTION_DAYS = 7
OUTPUT_CAP = 20_000


class JobError(Exception):
    """A job could not be started or found."""


@dataclass
class Job:
    id: str
    command: str
    pid: int
    started: float
    log_path: Path
    deadline: float
    ended: float | None = None
    returncode: int | None = None
    status: str = "running"  # running, done, failed, stopped, timed_out
    proc: Any = field(default=None, repr=False)
    log: IO[bytes] | None = field(default=None, repr=False)

    def seconds(self) -> float:
        return (self.ended or time.time()) - self.started


class JobManager:
    def __init__(self, cwd: Path, logs_dir: Path = JOBS_DIR) -> None:
        self.cwd = cwd
        self.logs_dir = logs_dir
        self._jobs: dict[str, Job] = {}
        self._counter = 0
        self._lock = threading.RLock()
        self._news: list[str] = []  # one entry per finished job, read by each subscriber
        logs_dir.mkdir(parents=True, exist_ok=True)
        self._cleanup_old_logs()
        atexit.register(self.close)

    # ----- starting and stopping -------------------------------------------

    def start(self, command: str, timeout: float | None = None) -> Job:
        with self._lock:
            self.poll()
            if sum(1 for j in self._jobs.values() if j.status == "running") >= MAX_RUNNING:
                raise JobError(f"{MAX_RUNNING} jobs are already running; stop one first (stop_job)")
            self._counter += 1
            job_id = f"j{self._counter}"
            log_path = self.logs_dir / f"{job_id}-{int(time.time())}.log"
            log = log_path.open("wb")
            kwargs: dict[str, Any] = {}
            if sys.platform == "win32":
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                kwargs["start_new_session"] = True
            try:
                proc = subprocess.Popen(
                    command, shell=True, cwd=str(self.cwd), stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, **kwargs,
                )
            except OSError as exc:
                log.close()
                raise JobError(f"could not start: {exc}") from exc
            limit = min(float(timeout or DEFAULT_TIMEOUT), MAX_TIMEOUT)
            now = time.time()
            job = Job(job_id, command, proc.pid, now, log_path, now + limit, proc=proc, log=log)
            self._jobs[job_id] = job
            return job

    def _finish(self, job: Job, status: str, returncode: int | None) -> None:
        job.status, job.returncode, job.ended = status, returncode, time.time()
        if job.log:
            job.log.close()
            job.log = None
        shown = job.command if len(job.command) <= 60 else job.command[:57] + "..."
        how = {"done": "finished (exit 0)", "failed": f"failed (exit {returncode})",
               "stopped": "was stopped", "timed_out": "ran out of time and was stopped"}[status]
        self._news.append(f"[background job {job.id} `{shown}` {how} after {job.seconds():.0f}s; "
                          f"job_output {job.id} shows its output]")

    def poll(self) -> None:
        """Notice jobs that ended and stop those past their deadline."""
        with self._lock:
            for job in self._jobs.values():
                if job.status != "running":
                    continue
                code = job.proc.poll()
                if code is not None:
                    self._finish(job, "done" if code == 0 else "failed", code)
                elif time.time() >= job.deadline:
                    _kill_tree(job.proc)
                    job.proc.wait(timeout=10)
                    self._finish(job, "timed_out", None)

    def stop(self, job_id: str) -> str:
        with self._lock:
            job = self._get(job_id)
            self.poll()
            if job.status != "running":
                return f"{job_id} is not running ({job.status})"
            _kill_tree(job.proc)
            try:
                job.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                job.proc.kill()
            self._finish(job, "stopped", None)
            return f"stopped {job_id}"

    def close(self) -> None:
        with self._lock:
            for job in self._jobs.values():
                if job.status == "running":
                    _kill_tree(job.proc)
                    try:
                        job.proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        job.proc.kill()
                    self._finish(job, "stopped", None)

    # ----- looking at jobs --------------------------------------------------

    def _get(self, job_id: str) -> Job:
        job = self._jobs.get(job_id.strip())
        if job is None:
            known = ", ".join(self._jobs) or "none yet"
            raise JobError(f"no job {job_id!r} (jobs: {known})")
        return job

    def list(self) -> list[Job]:
        self.poll()
        return list(self._jobs.values())

    def running(self) -> int:
        self.poll()
        return sum(1 for j in self._jobs.values() if j.status == "running")

    def output(self, job_id: str, lines: int = 40) -> str:
        self.poll()
        job = self._get(job_id)
        try:
            with job.log_path.open("rb") as fh:  # read only the end: a log can be huge
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - 200_000))
                text = fh.read().decode("utf-8", errors="replace")
        except OSError as exc:
            return f"could not read the log: {exc}"
        tail = "\n".join(text.splitlines()[-max(1, min(int(lines), 400)):])
        head = f"[{job.id} {job.status}, {job.seconds():.0f}s] "
        return head + (cap_output(tail, OUTPUT_CAP) if tail.strip() else "(no output yet)")

    def describe(self) -> str:
        jobs = self.list()
        if not jobs:
            return "no background jobs"
        return "\n".join(f"{j.id}  {j.status:<9} {j.seconds():>5.0f}s  pid {j.pid}  {j.command[:80]}"
                         for j in jobs)

    # ----- notices ------------------------------------------------------------

    def subscribe(self):  # type: ignore[no-untyped-def]
        """Return a function that yields each notice once for this subscriber."""
        cursor = {"n": len(self._news)}

        def drain() -> list[str]:
            self.poll()
            with self._lock:
                fresh = self._news[cursor["n"]:]
                cursor["n"] = len(self._news)
            return fresh

        return drain

    # ----- housekeeping --------------------------------------------------------

    def _cleanup_old_logs(self) -> None:
        cutoff = time.time() - LOG_RETENTION_DAYS * 86400
        for path in self.logs_dir.glob("*.log"):
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
            except OSError:
                pass
