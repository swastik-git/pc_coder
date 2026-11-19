"""A persistent symbol index for one project, kept in SQLite and refreshed incrementally.

Only files whose size or modification time changed are parsed again, so asking for an outline
or a definition is fast even in a large repository.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from pcoder.bm25 import BM25
from pcoder.codeintel.parsers import Symbol, extract_imports, extract_symbols, language_for
from pcoder.tools.workspace import SKIP_DIRS, is_denied_name

INDEX_DIR = Path.home() / ".pcoder" / "index"
MAX_FILES = 5000
MAX_INDEX_BYTES = 1_000_000
SCHEMA = 1

_TABLES = [
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)",
    ("CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, mtime_ns INTEGER NOT NULL,"
     " size INTEGER NOT NULL, lang TEXT NOT NULL)"),
    ("CREATE TABLE IF NOT EXISTS symbols (id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT NOT NULL,"
     " name TEXT NOT NULL, kind TEXT NOT NULL, line INTEGER NOT NULL, end_line INTEGER NOT NULL,"
     " signature TEXT NOT NULL, parent TEXT NOT NULL, doc TEXT NOT NULL, snippet TEXT NOT NULL)"),
    "CREATE INDEX IF NOT EXISTS symbols_name ON symbols (name)",
    "CREATE INDEX IF NOT EXISTS symbols_path ON symbols (path)",
    "CREATE TABLE IF NOT EXISTS imports (path TEXT NOT NULL, spec TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS imports_path ON imports (path)",
]


TEST_PENALTY = 0.45
_TEST_MARKERS = ("test_", "_test.", ".test.", ".spec.", "/tests/", "/test/", "__tests__", "conftest")


def is_test_path(path: str) -> bool:
    p = "/" + path.lower()
    return any(marker in p for marker in _TEST_MARKERS)


@dataclass
class Hit:
    path: str
    symbol: Symbol
    score: float = 0.0

    def line_text(self) -> str:
        s = self.symbol
        parent = f"{s.parent}." if s.parent else ""
        doc = f"  -- {s.doc}" if s.doc else ""
        return f"{self.path}:{s.line}  {s.kind} {parent}{s.name}  {s.signature}{doc}"


class CodeIndex:
    def __init__(self, root: Path, base: Path = INDEX_DIR, min_refresh_interval: float = 0.0) -> None:
        """min_refresh_interval: skip re-scanning the folder if it was scanned this recently and
        nothing was reported changed (mark_dirty). 0 always re-scans."""
        self.root = root.resolve()
        self._min_interval = min_refresh_interval
        self._last_refresh = 0.0
        self._dirty = True
        self._generation = 0  # bumped whenever the index content changes
        self._cache: dict[str, tuple[int, object]] = {}
        digest = hashlib.sha256(str(self.root).encode("utf-8")).hexdigest()[:16]
        base.mkdir(parents=True, exist_ok=True)
        self._db = base / f"{digest}.sqlite"
        self._lock = threading.Lock()
        with closing(self._connect()) as conn, conn:
            for statement in _TABLES:
                conn.execute(statement)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    connect = _connect  # also used by the semantic search to store vectors in the same file

    # ----- keeping the index current ---------------------------------------

    def _scan(self) -> dict[str, tuple[int, int, str]]:
        found: dict[str, tuple[int, int, str]] = {}
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for name in filenames:
                lang = language_for(name)
                if lang is None or is_denied_name(name):
                    continue
                full = Path(dirpath, name)
                try:
                    st = full.stat()
                except OSError:
                    continue
                if st.st_size > MAX_INDEX_BYTES:
                    continue
                found[full.relative_to(self.root).as_posix()] = (st.st_mtime_ns, st.st_size, lang)
                if len(found) >= MAX_FILES:
                    return found
        return found

    def mark_dirty(self) -> None:
        """A file was written: the next query re-scans even within min_refresh_interval."""
        self._dirty = True

    def _cached(self, name: str, build):  # type: ignore[no-untyped-def]
        """A value derived from the whole index (all symbols, keyword models), rebuilt only when
        the index content changed."""
        hit = self._cache.get(name)
        if hit is not None and hit[0] == self._generation:
            return hit[1]
        value = build()
        self._cache[name] = (self._generation, value)
        return value

    def refresh(self) -> tuple[int, int]:
        """Bring the index up to date. Returns (files parsed again, files removed)."""
        if (not self._dirty and self._min_interval
                and time.monotonic() - self._last_refresh < self._min_interval):
            return 0, 0
        with self._lock:
            self._dirty = False
            current = self._scan()
            with closing(self._connect()) as conn, conn:
                known = {r["path"]: (r["mtime_ns"], r["size"])
                         for r in conn.execute("SELECT path, mtime_ns, size FROM files")}
                removed = [p for p in known if p not in current]
                changed = [p for p, (m, sz, _) in current.items() if known.get(p) != (m, sz)]
                for path in removed:
                    self._forget(conn, path)
                for path in changed:
                    self._index_file(conn, path, *current[path])
            if changed or removed:
                self._generation += 1
            self._last_refresh = time.monotonic()
        return len(changed), len(removed)

    @staticmethod
    def _forget(conn: sqlite3.Connection, path: str) -> None:
        for table in ("files", "symbols", "imports"):
            conn.execute(f"DELETE FROM {table} WHERE path = ?", (path,))

    def _index_file(self, conn: sqlite3.Connection, path: str, mtime: int, size: int, lang: str) -> None:
        self._forget(conn, path)
        try:
            source = (self.root / path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        try:
            symbols = extract_symbols(lang, source)
            imports = extract_imports(lang, source)
        except Exception:  # noqa: BLE001 - one unparsable file must not break the whole index
            symbols, imports = [], []
        conn.execute("INSERT INTO files (path, mtime_ns, size, lang) VALUES (?,?,?,?)",
                     (path, mtime, size, lang))
        conn.executemany(
            "INSERT INTO symbols (path, name, kind, line, end_line, signature, parent, doc, snippet)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            [(path, s.name, s.kind, s.line, s.end_line, s.signature, s.parent, s.doc, s.snippet)
             for s in symbols])
        conn.executemany("INSERT INTO imports (path, spec) VALUES (?,?)", [(path, i) for i in imports])

    # ----- queries -----------------------------------------------------------

    @staticmethod
    def _hit(row: sqlite3.Row) -> Hit:
        return Hit(row["path"], Symbol(row["name"], row["kind"], row["line"], row["end_line"],
                                       row["signature"], row["parent"], row["doc"], row["snippet"]))

    def language_of(self, path: str) -> str | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT lang FROM files WHERE path = ?", (path,)).fetchone()
        return row["lang"] if row else None

    def outline(self, path: str) -> list[Symbol]:
        self.refresh()
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM symbols WHERE path = ? ORDER BY line", (path,)).fetchall()
        return [self._hit(r).symbol for r in rows]

    def find_definition(self, name: str) -> list[Hit]:
        """Exact name (or Parent.name) first; falls back to a case-insensitive match."""
        self.refresh()
        parent, _, leaf = name.rpartition(".")
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM symbols WHERE name = ? AND (? = '' OR parent = ?)"
                                " ORDER BY path, line", (leaf, parent, parent)).fetchall()
            if not rows:
                rows = conn.execute("SELECT * FROM symbols WHERE lower(name) = lower(?)"
                                    " ORDER BY path, line", (leaf,)).fetchall()
        return [self._hit(r) for r in rows]

    def definitions_for(self, names: set[str]) -> list[Hit]:
        """Definitions whose name is exactly one of `names` (no refresh: the caller did)."""
        if not names:
            return []
        marks = ",".join("?" * len(names))
        with closing(self._connect()) as conn:
            rows = conn.execute(f"SELECT * FROM symbols WHERE name IN ({marks}) ORDER BY path, line",
                                tuple(names)).fetchall()
        return [self._hit(r) for r in rows]

    def _all_symbols(self) -> list[Hit]:
        """Every symbol (fresh Hit objects each call, so callers may set scores freely)."""
        def load() -> list[Hit]:
            with closing(self._connect()) as conn:
                return [self._hit(r) for r in conn.execute("SELECT * FROM symbols")]
        cached: list[Hit] = self._cached("symbols", load)
        return [Hit(h.path, h.symbol) for h in cached]

    def search_symbols(self, query: str, limit: int = 20) -> list[Hit]:
        """Rank by how well the symbol *name* matches: exact, prefix, substring, then words."""
        self.refresh()
        q = query.strip().lower()
        if not q:
            return []
        hits = self._all_symbols()
        scored: list[Hit] = []
        names = self._cached("bm25-names", lambda: BM25([h.symbol.qualified for h in hits])) if hits else None
        words = names.top(query, limit * 3) if names else []
        bm25_score = dict(words)
        for i, h in enumerate(hits):
            name = h.symbol.name.lower()
            if name == q:
                h.score = 100
            elif name.startswith(q):
                h.score = 60
            elif q in name:
                h.score = 40
            elif i in bm25_score:
                h.score = bm25_score[i]
            else:
                continue
            scored.append(h)
        scored.sort(key=lambda h: (-h.score, h.path, h.symbol.line))
        return scored[:limit]

    def keyword_model(self) -> BM25:
        """BM25 over every symbol's name, signature, docs, path and body preview, in the order of
        _all_symbols(). Built once per index content."""
        def build() -> BM25:
            return BM25([f"{h.symbol.qualified} {h.symbol.qualified} {h.symbol.signature} "
                         f"{h.symbol.doc} {h.path} {h.symbol.snippet}" for h in self._all_symbols()])
        model: BM25 = self._cached("bm25-code", build)
        return model

    def find_code(self, query: str, limit: int = 8) -> list[Hit]:
        """Describe what you want; ranks symbols by name, signature, docs and a body preview."""
        self.refresh()
        hits = self._all_symbols()
        if not hits:
            return []
        model = self.keyword_model()
        ranked = []
        for i, score in model.top(query, limit * 4):
            hits[i].score = score * (TEST_PENALTY if is_test_path(hits[i].path) else 1.0)
            ranked.append(hits[i])
        ranked.sort(key=lambda h: -h.score)  # tests rank below the code they exercise
        return ranked[:limit]

    def all_paths(self) -> list[str]:
        with closing(self._connect()) as conn:
            return [r["path"] for r in conn.execute("SELECT path FROM files ORDER BY path")]

    def top_files(self, limit: int = 8) -> list[tuple[str, int]]:
        with closing(self._connect()) as conn:
            return [(r["path"], r["n"]) for r in conn.execute(
                "SELECT path, COUNT(*) AS n FROM symbols GROUP BY path ORDER BY n DESC, path LIMIT ?",
                (limit,))]

    def file_count(self) -> int:
        with closing(self._connect()) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])

    def languages(self) -> dict[str, int]:
        with closing(self._connect()) as conn:
            return {r["lang"]: r["n"] for r in
                    conn.execute("SELECT lang, COUNT(*) AS n FROM files GROUP BY lang ORDER BY n DESC")}

    # ----- imports -----------------------------------------------------------

    def _import_graph(self) -> dict[str, set[str]]:
        """file -> the local files it imports (packages from outside the project are ignored)."""
        with closing(self._connect()) as conn:
            files = {r["path"]: r["lang"] for r in conn.execute("SELECT path, lang FROM files")}
            specs: dict[str, list[str]] = {}
            for r in conn.execute("SELECT path, spec FROM imports"):
                specs.setdefault(r["path"], []).append(r["spec"])
        module = self._go_module()
        graph: dict[str, set[str]] = {}
        for path, lang in files.items():
            targets: set[str] = set()
            for spec in specs.get(path, []):
                targets |= resolve_import(lang, path, spec, set(files), module)
            targets.discard(path)
            graph[path] = targets
        return graph

    def _go_module(self) -> str:
        try:
            for line in (self.root / "go.mod").read_text(encoding="utf-8").splitlines():
                if line.startswith("module "):
                    return line.split(None, 1)[1].strip()
        except OSError:
            pass
        return ""

    def related(self, path: str) -> tuple[list[str], list[str]]:
        """(files this one imports, files that import this one)."""
        self.refresh()
        graph = self._import_graph()
        imported = sorted(graph.get(path, set()))
        importers = sorted(p for p, targets in graph.items() if path in targets)
        return imported, importers


def resolve_import(lang: str, path: str, spec: str, files: set[str], go_module: str = "") -> set[str]:
    """Map an import specifier to local project files (empty for outside packages)."""
    here = PurePosixPath(path).parent
    if lang == "python":
        dots = len(spec) - len(spec.lstrip("."))
        dotted = spec.lstrip(".").replace(".", "/")
        if dots:
            base = here
            for _ in range(dots - 1):  # one dot is this package, each extra dot goes one level up
                base = base.parent
            bases = [base]
        else:
            bases = [PurePosixPath("."), PurePosixPath("src"), here]
        candidates: list[PurePosixPath] = []
        for base in bases:
            target = base / dotted if dotted else base
            candidates += [PurePosixPath(f"{target}.py"), target / "__init__.py"]
        return {os.path.normpath(c.as_posix()).replace("\\", "/") for c in candidates} & files
    if lang in ("javascript", "typescript", "tsx"):
        if not spec.startswith("."):
            return set()
        target = PurePosixPath(os.path.normpath((here / spec).as_posix()).replace("\\", "/"))
        suffixes = ["", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
                    "/index.ts", "/index.tsx", "/index.js", "/index.jsx"]
        found = {f"{target}{s}" for s in suffixes} & files
        if not found and target.suffix in (".js", ".jsx"):  # TypeScript imports may say .js
            stem = target.with_suffix("")
            found = {f"{stem}{s}" for s in (".ts", ".tsx")} & files
        return found
    if lang == "go":
        if not go_module or not spec.startswith(go_module):
            return set()
        folder = spec[len(go_module):].strip("/")
        return {f for f in files if f.endswith(".go") and not f.endswith("_test.go")
                and PurePosixPath(f).parent.as_posix() == (folder or ".")}
    return set()
