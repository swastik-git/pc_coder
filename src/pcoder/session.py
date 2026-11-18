"""Conversation storage in SQLite under ~/.pcoder/sessions/sessions.sqlite.

* Many conversations per project folder, newest first (`/sessions`, `/resume`).
* Writes are atomic and the database runs in WAL mode, so a crash cannot corrupt a session.
* The schema is versioned; older databases are upgraded in place.
* Messages removed by summarising are archived and can be searched (BM25) later.
* Sessions saved by older versions as JSON files are imported automatically.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pcoder.bm25 import BM25

SESSIONS_DIR = Path.home() / ".pcoder" / "sessions"
SCHEMA_VERSION = 2
TITLE_CHARS = 70
ARCHIVE_CONTENT_CAP = 20_000
PLAN_MARK = "[PLAN MODE:"

# Version 1 is the original layout; later versions are applied in order as upgrades.
_V1 = [
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)",
    ("CREATE TABLE IF NOT EXISTS sessions ("
     " id TEXT PRIMARY KEY, root TEXT NOT NULL, title TEXT NOT NULL DEFAULT '',"
     " created TEXT NOT NULL, updated TEXT NOT NULL, messages TEXT NOT NULL,"
     " usage TEXT NOT NULL)"),
    "CREATE INDEX IF NOT EXISTS sessions_root ON sessions (root, updated)",
    ("CREATE TABLE IF NOT EXISTS archive ("
     " id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, ts TEXT NOT NULL,"
     " role TEXT NOT NULL, content TEXT NOT NULL)"),
    "CREATE INDEX IF NOT EXISTS archive_session ON archive (session_id)",
]
_UPGRADES: dict[int, list[str]] = {
    2: [
        "ALTER TABLE sessions ADD COLUMN mode TEXT NOT NULL DEFAULT 'execute'",
        "ALTER TABLE sessions ADD COLUMN message_count INTEGER NOT NULL DEFAULT 0",
    ],
}


@dataclass
class SessionInfo:
    id: str
    root: str
    title: str
    created: str
    updated: str
    message_count: int
    mode: str


@dataclass
class LoadedSession:
    id: str
    messages: list[dict[str, Any]]
    usage: dict[str, int]
    mode: str


@dataclass
class ArchiveHit:
    id: int
    role: str
    snippet: str
    score: float


def new_session_id() -> str:
    return uuid.uuid4().hex[:12]


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _digest(root: Path) -> str:
    return hashlib.sha256(str(root.resolve()).encode("utf-8")).hexdigest()[:16]


def session_path(root: Path, base: Path = SESSIONS_DIR) -> Path:
    """The file name older versions used for this folder (still used to find old data)."""
    return base / f"{_digest(root)}.json"


def todo_path(root: Path, base: Path = SESSIONS_DIR) -> Path:
    return session_path(root, base).with_suffix(".todos.json")


def make_title(messages: list[dict[str, Any]]) -> str:
    for message in messages:
        if message.get("role") != "user" or not isinstance(message.get("content"), str):
            continue
        lines = [ln for ln in message["content"].splitlines() if not ln.startswith(PLAN_MARK)]
        text = " ".join(" ".join(lines).split())
        if text:
            return text[:TITLE_CHARS] + ("…" if len(text) > TITLE_CHARS else "")
    return "(empty conversation)"


def _flatten(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str) and content:
        text = content
    elif message.get("tool_calls"):
        text = "tool calls: " + json.dumps(message["tool_calls"], ensure_ascii=False)
    else:
        text = ""
    return text[:ARCHIVE_CONTENT_CAP]


class SessionStore:
    def __init__(self, base: Path = SESSIONS_DIR) -> None:
        self.base = base
        self._db = base / "sessions.sqlite"
        self._ready = False
        self._migrated: set[str] = set()

    # ----- plumbing --------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        self.base.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db, timeout=10)
        conn.row_factory = sqlite3.Row
        if not self._ready:
            self._init(conn)
            self._ready = True
        return conn

    @staticmethod
    def _init(conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        version = int(row[0]) if row else 0
        if version == 0:
            for statement in _V1:
                conn.execute(statement)
            version = 1
        for target in range(version + 1, SCHEMA_VERSION + 1):
            for statement in _UPGRADES.get(target, []):
                conn.execute(statement)
        conn.execute("INSERT INTO meta (key, value) VALUES ('schema_version', ?)"
                     " ON CONFLICT(key) DO UPDATE SET value = excluded.value", (str(SCHEMA_VERSION),))
        conn.commit()

    def schema_version(self) -> int:
        with closing(self._connect()) as conn:
            return int(conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0])

    # ----- sessions --------------------------------------------------------

    def save(self, root: Path, messages: list[dict[str, Any]], usage: dict[str, int] | None = None,
             session_id: str | None = None, mode: str = "execute") -> str:
        """Save a conversation. Without session_id, the folder's newest session is updated."""
        self._import_legacy(root)
        root_text = str(root.resolve())
        with closing(self._connect()) as conn, conn:
            if session_id is None:
                row = conn.execute("SELECT id FROM sessions WHERE root = ? "
                                   "ORDER BY updated DESC, rowid DESC LIMIT 1", (root_text,)).fetchone()
                session_id = row["id"] if row else new_session_id()
            now = _now()
            conn.execute(
                "INSERT INTO sessions (id, root, title, created, updated, messages, usage, mode,"
                " message_count) VALUES (?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT(id) DO UPDATE SET updated = excluded.updated,"
                " messages = excluded.messages, usage = excluded.usage, mode = excluded.mode,"
                " message_count = excluded.message_count,"
                " title = CASE WHEN sessions.title = '' THEN excluded.title ELSE sessions.title END",
                (session_id, root_text, make_title(messages), now, now,
                 json.dumps(messages, ensure_ascii=False),
                 json.dumps(usage or {"prompt": 0, "completion": 0}), mode, len(messages)),
            )
        return session_id

    def load(self, root: Path, session_id: str | None = None) -> LoadedSession | None:
        self._import_legacy(root)
        with closing(self._connect()) as conn:
            if session_id is None:
                row = conn.execute("SELECT * FROM sessions WHERE root = ? "
                                   "ORDER BY updated DESC, rowid DESC LIMIT 1",
                                   (str(root.resolve()),)).fetchone()
            else:
                row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            return None
        return LoadedSession(row["id"], json.loads(row["messages"]), json.loads(row["usage"]),
                             row["mode"])

    def list_sessions(self, root: Path, limit: int = 30) -> list[SessionInfo]:
        self._import_legacy(root)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT id, root, title, created, updated, message_count, mode FROM sessions"
                " WHERE root = ? ORDER BY updated DESC, rowid DESC LIMIT ?",
                (str(root.resolve()), limit)).fetchall()
        return [SessionInfo(r["id"], r["root"], r["title"], r["created"], r["updated"],
                            r["message_count"], r["mode"]) for r in rows]

    def delete(self, session_id: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            conn.execute("DELETE FROM archive WHERE session_id = ?", (session_id,))

    def prune(self, days: int, now: float | None = None) -> int:
        """Delete conversations (and their archives) not updated for `days` days."""
        cutoff = datetime.fromtimestamp((time.time() if now is None else now) - days * 86400)
        stamp = cutoff.isoformat(timespec="seconds")
        with closing(self._connect()) as conn, conn:
            old = [r["id"] for r in conn.execute("SELECT id FROM sessions WHERE updated < ?", (stamp,))]
            for session_id in old:
                conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
                conn.execute("DELETE FROM archive WHERE session_id = ?", (session_id,))
        return len(old)

    # ----- archive ---------------------------------------------------------

    def archive(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        now = _now()
        rows = [(session_id, now, str(m.get("role", "")), _flatten(m)) for m in messages]
        with closing(self._connect()) as conn, conn:
            conn.executemany("INSERT INTO archive (session_id, ts, role, content) VALUES (?,?,?,?)",
                             [r for r in rows if r[3]])

    def search_archive(self, session_id: str, query: str, limit: int = 5) -> list[ArchiveHit]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT id, role, content FROM archive WHERE session_id = ?",
                                (session_id,)).fetchall()
        if not rows:
            return []
        ranking = BM25([r["content"] for r in rows]).top(query, limit)
        return [ArchiveHit(rows[i]["id"], rows[i]["role"],
                           " ".join(rows[i]["content"][:240].split()), score)
                for i, score in ranking]

    def read_archive(self, session_id: str, chunk_id: int, max_chars: int = 6000) -> str | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT role, content FROM archive WHERE id = ? AND session_id = ?",
                               (chunk_id, session_id)).fetchone()
        if row is None:
            return None
        text = row["content"]
        more = f"\n... [{len(text) - max_chars} more characters]" if len(text) > max_chars else ""
        return f"[{row['role']}]\n{text[:max_chars]}{more}"

    def archive_count(self, session_id: str) -> int:
        with closing(self._connect()) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM archive WHERE session_id = ?",
                                    (session_id,)).fetchone()[0])

    # ----- older JSON sessions ---------------------------------------------

    def _import_legacy(self, root: Path) -> None:
        key = str(root.resolve())
        if key in self._migrated:
            return
        self._migrated.add(key)
        old = session_path(root, self.base)
        if not old.is_file():
            return
        try:
            data = json.loads(old.read_text(encoding="utf-8"))
            messages, usage = data["messages"], data.get("usage") or {"prompt": 0, "completion": 0}
        except (OSError, ValueError, KeyError):
            return
        session_id = new_session_id()
        self.save(root, messages, usage, session_id=session_id)
        archive = old.with_suffix(".archive.jsonl")
        if archive.is_file():
            lines = [json.loads(ln) for ln in archive.read_text(encoding="utf-8").splitlines() if ln]
            self.archive(session_id, lines)
            archive.rename(archive.with_suffix(".jsonl.imported"))
        old.rename(old.with_suffix(".json.imported"))  # never import the same file twice


class ActiveSession:
    """The conversation currently on screen: a folder plus a session id."""

    def __init__(self, root: Path, base: Path = SESSIONS_DIR, session_id: str | None = None) -> None:
        self.root = root
        self.store = SessionStore(base)
        self.id = session_id or new_session_id()

    def save(self, messages: list[dict[str, Any]], usage: dict[str, int], mode: str = "execute") -> None:
        self.id = self.store.save(self.root, messages, usage, self.id, mode)

    def archive(self, messages: list[dict[str, Any]]) -> None:
        self.store.archive(self.id, messages)

    def start_new(self) -> None:
        self.id = new_session_id()

    def recall(self, query: str, limit: int = 5) -> str:
        hits = self.store.search_archive(self.id, query, limit)
        if not hits:
            n = self.store.archive_count(self.id)
            return ("nothing archived matches" if n else
                    "nothing has been archived yet (the conversation has not been summarised)")
        return "\n".join(f"#{h.id} [{h.role}] {h.snippet}" for h in hits) + (
            "\nUse read_context_chunk with a # number to read one in full.")

    def read_chunk(self, chunk_id: int) -> str:
        return self.store.read_archive(self.id, chunk_id) or f"no archived chunk #{chunk_id}"


# ----- compatibility helpers used by older code and tests -------------------------------------

def save_session(root: Path, messages: list[dict[str, Any]], usage: dict[str, int] | None = None,
                 base: Path = SESSIONS_DIR, session_id: str | None = None,
                 mode: str = "execute") -> str:
    return SessionStore(base).save(root, messages, usage, session_id, mode)


def load_session(root: Path, base: Path = SESSIONS_DIR, session_id: str | None = None
                 ) -> tuple[list[dict[str, Any]], dict[str, int]] | None:
    """Return (messages, usage) for the folder's newest session, or None."""
    loaded = SessionStore(base).load(root, session_id)
    return (loaded.messages, loaded.usage) if loaded else None


def archive_messages(root: Path, messages: list[dict[str, Any]], base: Path = SESSIONS_DIR,
                     session_id: str | None = None) -> None:
    store = SessionStore(base)
    latest = store.load(root)
    store.archive(session_id or (latest.id if latest else new_session_id()), messages)
