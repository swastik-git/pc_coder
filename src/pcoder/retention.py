"""Housekeeping: old conversations, idle code indexes and old evaluation results are removed so
~/.pcoder does not grow forever. Runs at most once a day, at start-up."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

from pcoder.session import SessionStore

log = logging.getLogger("pcoder.retention")

HOME_DIR = Path.home() / ".pcoder"
DEFAULT_DAYS = 90
INDEX_IDLE_DAYS = 45  # a code index not touched for this long belongs to a project not in use
EVAL_DAYS = 60
STAMP = "retention.stamp"
DAY = 86400.0


@dataclass
class CleanupReport:
    sessions: int = 0
    indexes: int = 0
    eval_files: int = 0

    def __bool__(self) -> bool:
        return bool(self.sessions or self.indexes or self.eval_files)

    def describe(self) -> str:
        return (f"removed {self.sessions} old conversations, {self.indexes} idle code indexes, "
                f"{self.eval_files} old evaluation files")


def retention_days() -> int:
    """PCODER_RETENTION_DAYS: how long conversations are kept (0 keeps everything)."""
    raw = os.environ.get("PCODER_RETENTION_DAYS", "").strip()
    try:
        return max(int(raw), 0) if raw else DEFAULT_DAYS
    except ValueError:
        return DEFAULT_DAYS


def _old_files(folder: Path, pattern: str, cutoff: float) -> list[Path]:
    if not folder.is_dir():
        return []
    out = []
    for path in folder.glob(pattern):
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                out.append(path)
        except OSError:
            continue
    return out


def cleanup(home: Path = HOME_DIR, days: int | None = None, now: float | None = None,
            force: bool = False) -> CleanupReport:
    """Delete what is old. Returns what was removed (all zero when nothing was due)."""
    report = CleanupReport()
    now = time.time() if now is None else now
    days = retention_days() if days is None else days
    if days == 0 or not home.is_dir():
        return report
    stamp = home / STAMP
    try:
        if not force and stamp.is_file() and now - stamp.stat().st_mtime < DAY:
            return report
    except OSError:
        pass
    try:
        if (home / "sessions").is_dir():
            report.sessions = SessionStore(home / "sessions").prune(days, now)
    except Exception:
        log.exception("pruning sessions failed")
    for path in _old_files(home / "index", "*.sqlite", now - INDEX_IDLE_DAYS * DAY):
        try:
            path.unlink()
            for sidecar in (path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")):
                sidecar.unlink(missing_ok=True)
            report.indexes += 1
        except OSError:
            continue
    for path in _old_files(home / "evals", "*", now - EVAL_DAYS * DAY):
        try:
            path.unlink()
            report.eval_files += 1
        except OSError:
            continue
    try:
        stamp.write_text(str(int(now)), encoding="utf-8")
        os.utime(stamp, (now, now))
    except OSError:
        pass
    if report:
        log.info(report.describe())
    return report
