"""Spend ledger: one row per model call, in SQLite under ~/.pcoder/ledger.sqlite.

Used for the daily and monthly token limits and for reporting spend across sessions.
The provider reports the real dollar cost of each call; it is stored in millionths of a
dollar (cost_micro), so totals are exact and need no price table.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path

LEDGER_PATH = Path.home() / ".pcoder" / "ledger.sqlite"


class Ledger:
    def __init__(self, path: Path = LEDGER_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Calls come from the interface thread and from worker threads (embeddings, sub-agents),
        # so one lock guards the single connection.
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS calls ("
            " id INTEGER PRIMARY KEY, ts TEXT NOT NULL, root TEXT NOT NULL, model TEXT NOT NULL,"
            " prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL)"
        )
        existing = {row[1] for row in self._conn.execute("PRAGMA table_info(calls)")}
        for column in ("cached_tokens", "cost_micro"):  # added later: migrate older ledgers
            if column not in existing:
                self._conn.execute(f"ALTER TABLE calls ADD COLUMN {column} INTEGER NOT NULL DEFAULT 0")
        self._conn.commit()

    def record(
        self, root: str, model: str, prompt_tokens: int, completion_tokens: int,
        cached_tokens: int = 0, cost_micro: int = 0,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO calls (ts, root, model, prompt_tokens, completion_tokens,"
                " cached_tokens, cost_micro) VALUES (?,?,?,?,?,?,?)",
                (datetime.now().isoformat(timespec="seconds"), root, model,
                 int(prompt_tokens), int(completion_tokens), int(cached_tokens), int(cost_micro)),
            )
            self._conn.commit()

    def _sum(self, expression: str, prefix: str) -> int:
        with self._lock:
            row = self._conn.execute(
                f"SELECT COALESCE(SUM({expression}), 0) FROM calls"
                " WHERE substr(ts, 1, length(?)) = ?",
                (prefix, prefix),
            ).fetchone()
        return int(row[0])

    def spent_today(self) -> int:
        return self._sum("prompt_tokens + completion_tokens", datetime.now().strftime("%Y-%m-%d"))

    def spent_this_month(self) -> int:
        return self._sum("prompt_tokens + completion_tokens", datetime.now().strftime("%Y-%m"))

    def dollars_today(self) -> float:
        return self._sum("cost_micro", datetime.now().strftime("%Y-%m-%d")) / 1_000_000

    def dollars_this_month(self) -> float:
        return self._sum("cost_micro", datetime.now().strftime("%Y-%m")) / 1_000_000

    def close(self) -> None:
        self._conn.close()
