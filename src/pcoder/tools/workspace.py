"""Workspace sandboxing: every file path the agent touches must stay inside the root.

Line endings are preserved: editing a CRLF file keeps CRLF, editing an LF file keeps LF,
so diffs only show real changes on any operating system.
"""

from __future__ import annotations

import contextlib
import fnmatch
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path

from pcoder.tools.process import run_command

SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", ".tox", "dist", "build", "target", "vendor", ".gradle", ".idea", ".vs",
    "obj", ".next", ".nuxt", "coverage", ".terraform", "Pods", ".dart_tool", ".cache",
}
DENY_NAME_PATTERNS = (
    ".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_ed25519*", "id_ecdsa*", "*.p12", "*.pfx",
    "*.keystore", "*.jks", "*.kdbx", "*.ppk", ".netrc", ".npmrc", ".pypirc", ".git-credentials",
    "*.env", "credentials", "credentials.json", "secrets.json", "secrets.yml", "secrets.yaml",
    "secrets.toml", "service-account*.json", "*.tfvars", "*.tfstate", ".htpasswd", ".pgpass",
)
ALLOWED_TEMPLATE_NAMES = {".env.example", ".env.sample", ".env.template"}
MAX_FILE_BYTES = 2_000_000
MAX_READ_LINES = 2000
OUTPUT_CAP = 20_000
RG_TIMEOUT = 60


class WorkspaceError(Exception):
    """Raised when a path is outside the workspace, denied, or an edit cannot be applied."""


def is_denied_name(name: str) -> bool:
    if name in ALLOWED_TEMPLATE_NAMES:
        return False
    return any(fnmatch.fnmatch(name, pat) for pat in DENY_NAME_PATTERNS)


def _apply_one(text: str, old: str, new: str, replace_all: bool = False) -> str:
    """Replace one occurrence of old with new (or every occurrence with replace_all).

    Tries an exact match first. If that fails, falls back to matching whole lines while
    ignoring leading/trailing whitespace differences, and re-indents the new text to the
    indentation of the matched lines. Text must use "\\n" line endings.
    """
    if not old:
        raise WorkspaceError("old_string must not be empty")
    count = text.count(old)
    if replace_all:
        if count == 0:
            raise WorkspaceError("old_string not found; read the file again and copy it exactly")
        return text.replace(old, new)
    if count == 1:
        return text.replace(old, new, 1)
    if count > 1:
        raise WorkspaceError(
            f"old_string matches {count} places; include more surrounding lines to make it "
            "unique, or set replace_all to change every occurrence"
        )

    file_lines = text.splitlines(keepends=True)
    old_lines = old.splitlines()
    if not old_lines:
        raise WorkspaceError("old_string must not be blank")
    wanted = [line.strip() for line in old_lines]
    hits = [
        i for i in range(len(file_lines) - len(wanted) + 1)
        if all(file_lines[i + k].strip() == wanted[k] for k in range(len(wanted)))
    ]
    if not hits:
        raise WorkspaceError("old_string not found; read the file again and copy the text exactly")
    if len(hits) > 1:
        raise WorkspaceError(
            f"old_string matches {len(hits)} places; include more surrounding lines to make it "
            "unique"
        )
    start = hits[0]
    end = start + len(wanted)
    file_indent = _leading_ws(file_lines[start])
    old_indent = _leading_ws(old_lines[0])
    new_lines = []
    for line in new.splitlines():
        if file_indent != old_indent and line.startswith(old_indent):
            line = file_indent + line[len(old_indent):]
        new_lines.append(line)
    replacement = "\n".join(new_lines)
    if new_lines and (end < len(file_lines) or file_lines[end - 1].endswith("\n")):
        replacement += "\n"
    return "".join(file_lines[:start]) + replacement + "".join(file_lines[end:])


def _leading_ws(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _write_bytes_text(path: Path, text: str) -> None:
    """Write text exactly as given (no newline translation), atomically, keeping the existing
    file's permissions (an edited script stays executable)."""
    tmp = path.with_name(path.name + ".pcoder-tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        if path.exists():
            with contextlib.suppress(OSError):
                shutil.copymode(path, tmp)
        tmp.replace(path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


class Workspace:
    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root).resolve()
        self.touched: set[str] = set()  # files written or edited this turn (relative paths)
        self.session_touched: set[str] = set()  # ... and over the whole session
        self.on_change: list[Callable[[str], None]] = []  # called with each changed path

    # ----- paths ---------------------------------------------------------

    def resolve(self, path: str) -> Path:
        if not path or not path.strip():
            raise WorkspaceError("empty path")
        raw = Path(path)
        target = (raw if raw.is_absolute() else self.root / raw).resolve()
        if not target.is_relative_to(self.root):
            raise WorkspaceError(f"path is outside the workspace: {path}")
        if is_denied_name(target.name):
            raise WorkspaceError(f"access to secret-looking file is denied: {path}")
        return target

    def _mark(self, rel: str) -> None:
        self.touched.add(rel)
        self.session_touched.add(rel)
        self._changed(rel)

    def _changed(self, rel: str) -> None:
        for listener in self.on_change:
            listener(rel)

    def rel(self, p: Path) -> str:
        return p.relative_to(self.root).as_posix()

    # ----- reading -------------------------------------------------------

    def _read_checked(self, path: str) -> tuple[Path, bytes]:
        p = self.resolve(path)
        if not p.is_file():
            raise WorkspaceError(f"not a file: {path}")
        size = p.stat().st_size
        if size > MAX_FILE_BYTES:
            raise WorkspaceError(f"file too large ({size} bytes): {path}")
        data = p.read_bytes()
        if b"\x00" in data[:8192]:
            raise WorkspaceError(f"binary file, not shown: {path}")
        return p, data

    def read_text(self, path: str, start: int | None = None, end: int | None = None) -> str:
        p, data = self._read_checked(path)
        lines = data.decode("utf-8", errors="replace").splitlines()
        lo = max(start or 1, 1)
        hi = min(end or len(lines), len(lines))
        capped = hi - lo + 1 > MAX_READ_LINES
        if capped:
            hi = lo + MAX_READ_LINES - 1
        numbered = [f"{i:6d}\t{lines[i - 1]}" for i in range(lo, hi + 1)]
        out = f"# {self.rel(p)} ({len(lines)} lines)\n" + "\n".join(numbered)
        if capped:
            out += (f"\n... showing lines {lo}-{hi} of {len(lines)}; "
                    "use start_line and end_line to read more")
        return out

    # ----- writing -------------------------------------------------------

    def write_text(self, path: str, content: str) -> str:
        p = self.resolve(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        text = content.replace("\r\n", "\n")
        if p.is_file():
            try:
                if b"\r\n" in p.read_bytes()[:MAX_FILE_BYTES]:
                    text = text.replace("\n", "\r\n")  # keep the file's existing CRLF endings
            except OSError:
                pass
        _write_bytes_text(p, text)
        self._mark(self.rel(p))
        return f"wrote {self.rel(p)} ({len(content)} chars)"

    def edit_text(self, path: str, old: str, new: str, replace_all: bool = False) -> str:
        return self.apply_edits(path, [(old, new)], replace_all)

    def apply_edits(
        self, path: str, edits: list[tuple[str, str]], replace_all: bool = False
    ) -> str:
        """Apply edits in order, all or nothing: if any edit fails, the file is not changed."""
        p, data = self._read_checked(path)
        if not edits:
            raise WorkspaceError("no edits given")
        try:
            raw = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise WorkspaceError(f"file is not valid UTF-8, edit refused: {path}") from exc
        crlf = "\r\n" in raw
        text = raw.replace("\r\n", "\n")
        for i, (old, new) in enumerate(edits, 1):
            try:
                text = _apply_one(
                    text, old.replace("\r\n", "\n"), new.replace("\r\n", "\n"), replace_all
                )
            except WorkspaceError as exc:
                raise WorkspaceError(f"edit {i} of {len(edits)}: {exc}") from exc
        if crlf:
            text = text.replace("\n", "\r\n")
        _write_bytes_text(p, text)
        self._mark(self.rel(p))
        return f"edited {self.rel(p)} ({len(edits)} change{'s' if len(edits) > 1 else ''})"

    def move_file(self, src: str, dst: str) -> str:
        source, target = self.resolve(src), self.resolve(dst)
        if not source.is_file():
            raise WorkspaceError(f"not a file: {src}")
        if target.exists():
            raise WorkspaceError(f"destination already exists: {dst}")
        target.parent.mkdir(parents=True, exist_ok=True)
        source.replace(target)
        self.touched.discard(self.rel(source))
        self._mark(self.rel(target))
        return f"moved {self.rel(source)} -> {self.rel(target)}"

    def delete_file(self, path: str) -> str:
        p = self.resolve(path)
        if not p.is_file():
            raise WorkspaceError(f"not a file (only single files can be deleted): {path}")
        p.unlink()
        self.touched.discard(self.rel(p))
        self._changed(self.rel(p))
        return f"deleted {self.rel(p)}"

    # ----- listing and searching ----------------------------------------

    def list_dir(self, path: str = ".") -> str:
        p = self.resolve(path)
        if not p.is_dir():
            raise WorkspaceError(f"not a directory: {path}")
        entries = []
        for child in sorted(p.iterdir(), key=lambda c: (c.is_file(), c.name.lower())):
            if child.name in SKIP_DIRS:
                continue
            entries.append(child.name + ("/" if child.is_dir() else ""))
        return "\n".join(entries) or "(empty)"

    def _rg_filters(self) -> list[str]:
        """ripgrep globs that apply the same skip and secret rules as the Python fallback."""
        args = ["--hidden", "--path-separator", "/", "-g", "!.git"]
        for name in sorted(SKIP_DIRS):
            args += ["-g", f"!{name}"]
        for pat in DENY_NAME_PATTERNS:
            args += ["-g", f"!{pat}"]
        for name in sorted(ALLOWED_TEMPLATE_NAMES):
            args += ["-g", name]
        return args

    def find_files(self, pattern: str, max_hits: int = 200) -> str:
        """List files whose name or workspace-relative path matches a glob like '*.py'."""
        rg = shutil.which("rg")
        if rg:
            res = run_command(
                [rg, "--files", *self._rg_filters(), "-g", pattern], str(self.root), RG_TIMEOUT
            )
            if res.returncode in (0, 1):
                found = sorted(line for line in res.stdout.splitlines() if line)
                if len(found) > max_hits:
                    return "\n".join(found[:max_hits]) + f"\n... stopped at {max_hits} files"
                return "\n".join(found) or "no files match"
        hits: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for name in sorted(filenames):
                if is_denied_name(name):
                    continue
                rel = Path(dirpath, name).relative_to(self.root).as_posix()
                if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(name, pattern):
                    hits.append(rel)
                    if len(hits) >= max_hits:
                        return "\n".join(hits) + f"\n... stopped at {max_hits} files"
        return "\n".join(hits) or "no files match"

    def search(self, pattern: str, glob: str = "*", max_hits: int = 200) -> str:
        """Regex search. Uses ripgrep when installed (fast, honours .gitignore), else Python."""
        rg = shutil.which("rg")
        if rg:
            found = self._search_rg(rg, pattern, glob, max_hits)
            if found is not None:
                return found
        return self._search_python(pattern, glob, max_hits)

    def _search_rg(self, rg: str, pattern: str, glob: str, max_hits: int) -> str | None:
        argv = [rg, "--line-number", "--no-heading", "--color", "never", "--max-filesize", "2M",
                "--max-columns", "300", *self._rg_filters(), "-e", pattern]
        if glob and glob != "*":
            argv += ["-g", glob]
        res = run_command(argv, str(self.root), RG_TIMEOUT)
        if res.returncode == 1:
            return "no matches"
        if res.returncode != 0:
            return None  # regex syntax ripgrep rejects, or another error: use the Python search
        hits = []
        for line in res.stdout.splitlines():
            m = re.match(r"^(.*?):(\d+):(.*)$", line)
            if m:
                hits.append(f"{m.group(1)}:{m.group(2)}: {m.group(3).strip()[:200]}")
        if len(hits) > max_hits:
            return "\n".join(hits[:max_hits]) + f"\n... stopped at {max_hits} hits"
        return "\n".join(hits) or "no matches"

    def _search_python(self, pattern: str, glob: str, max_hits: int) -> str:
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            raise WorkspaceError(f"invalid regex: {exc}") from exc
        hits: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for name in filenames:
                if is_denied_name(name):
                    continue
                fp = Path(dirpath) / name
                if not (fnmatch.fnmatch(name, glob) or ("/" in glob and fnmatch.fnmatch(self.rel(fp), glob))):
                    continue
                try:
                    if fp.stat().st_size > MAX_FILE_BYTES:
                        continue
                    lines = fp.read_text(encoding="utf-8", errors="strict").splitlines()
                except (OSError, UnicodeDecodeError):
                    continue
                for n, line in enumerate(lines, 1):
                    if rx.search(line):
                        hits.append(f"{self.rel(fp)}:{n}: {line.strip()[:200]}")
                        if len(hits) >= max_hits:
                            return "\n".join(hits) + f"\n... stopped at {max_hits} hits"
        return "\n".join(hits) or "no matches"


def cap_output(text: str, limit: int = OUTPUT_CAP) -> str:
    """Keep the head and tail of long output so the model sees both the start and the errors."""
    if len(text) <= limit:
        return text
    half = limit // 2
    omitted = len(text) - limit
    return f"{text[:half]}\n... [{omitted} chars omitted] ...\n{text[-half:]}"
