"""Diagnostic log: ~/.pcoder/logs/pcoder.log (rotating).

It records what happened (model calls with token counts and cost, tools with timings, guard
actions, errors) but never conversation text or file contents. Anything secret-looking is
redacted before it is written.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from pcoder.security import redact

LOG_DIR = Path.home() / ".pcoder" / "logs"
LOG_NAME = "pcoder.log"
MAX_BYTES = 1_000_000
BACKUPS = 3
_MARK = "_pcoder_handler"


class _RedactFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage())
        record.args = ()
        return True


def setup_logging(log_dir: Path = LOG_DIR, level: int = logging.INFO) -> Path:
    """Start logging to a rotating file. Safe to call more than once."""
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / LOG_NAME
    root = logging.getLogger("pcoder")
    root.setLevel(level)
    for handler in root.handlers:
        if getattr(handler, _MARK, None) == str(path):
            return path
    handler = RotatingFileHandler(path, maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8")
    setattr(handler, _MARK, str(path))
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s  %(message)s"))
    handler.addFilter(_RedactFilter())
    root.addHandler(handler)
    root.propagate = False
    return path


def tail(log_dir: Path = LOG_DIR, lines: int = 25) -> str:
    path = log_dir / LOG_NAME
    if not path.is_file():
        return f"no log yet ({path})"
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"could not read {path}: {exc}"
    return f"{path}\n" + "\n".join(text.splitlines()[-lines:])
