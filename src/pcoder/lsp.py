"""A small Language Server Protocol client.

pcoder talks to the language servers you have installed (gopls, pyright, typescript-language-server,
rust-analyzer, clangd) over stdio. Servers start on first use, one per language, and stop when pcoder
exits. Nothing here is required: without a server the code index tools still work.

Positions follow the protocol (0-based lines, UTF-16 columns); the tool layer converts from the
1-based lines and columns the model sees.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlparse

from pcoder.tools.process import _kill_tree

log = logging.getLogger("pcoder.lsp")

USER_CONFIG = Path.home() / ".pcoder" / "lsp.json"
LSP_BIN_DIR = Path.home() / ".pcoder" / "lsp" / "node_modules" / ".bin"
REQUEST_TIMEOUT = 40.0
INIT_TIMEOUT = 90.0  # gopls may load a whole module before it answers
DIAGNOSTIC_WAIT = 12.0
MAX_MESSAGE_BYTES = 64 * 1024 * 1024


class LspError(Exception):
    """A language server problem the model can understand (missing, crashed, timed out)."""


@dataclass(frozen=True)
class ServerSpec:
    key: str
    command: tuple[str, ...]
    extensions: tuple[str, ...]
    install: str
    language_ids: dict[str, str] = field(default_factory=dict)  # extension -> languageId
    default_language_id: str = ""


BUILTIN_SERVERS: tuple[ServerSpec, ...] = (
    ServerSpec("python", ("pyright-langserver", "--stdio"), (".py", ".pyi"),
               "pip install pyright   (or: npm i -g pyright)", {}, "python"),
    ServerSpec("go", ("gopls",), (".go",),
               "go install golang.org/x/tools/gopls@latest", {}, "go"),
    ServerSpec("typescript", ("typescript-language-server", "--stdio"),
               (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts"),
               "npm i -g typescript typescript-language-server",
               {".ts": "typescript", ".mts": "typescript", ".cts": "typescript",
                ".tsx": "typescriptreact", ".jsx": "javascriptreact", ".js": "javascript",
                ".mjs": "javascript", ".cjs": "javascript"}, "javascript"),
    ServerSpec("rust", ("rust-analyzer",), (".rs",), "rustup component add rust-analyzer", {}, "rust"),
    ServerSpec("c", ("clangd",), (".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh"),
               "install clangd (LLVM)", {".c": "c", ".h": "c"}, "cpp"),
)


# ----- locating servers --------------------------------------------------------------------


def search_dirs() -> list[str]:
    """PATH plus the places language servers usually land and are often not on PATH."""
    dirs = [str(LSP_BIN_DIR), str(Path(sys.executable).resolve().parent),
            str(Path(sys.executable).resolve().parent / "Scripts")]
    gopath = os.environ.get("GOBIN") or os.path.join(os.environ.get("GOPATH") or
                                                     str(Path.home() / "go"), "bin")
    dirs.append(gopath)
    dirs.append(str(Path.home() / ".cargo" / "bin"))
    appdata = os.environ.get("APPDATA")
    if appdata:
        dirs.append(os.path.join(appdata, "npm"))
    return [d for d in dirs if d and os.path.isdir(d)]


def which(command: str) -> str | None:
    found = shutil.which(command)
    if found:
        return found
    return shutil.which(command, path=os.pathsep.join(search_dirs()))


def _tsc_major(exe: str) -> int:
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=20,
                             check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    m = re.search(r"(\d+)\.\d+", out)
    return int(m.group(1)) if m else 0


def resolve_command(spec: ServerSpec, root: Path, cache: dict[str, tuple[str, tuple[str, ...]] | None]
                    ) -> tuple[str, tuple[str, ...]] | None:
    """(executable, arguments) to start this server, or None when it is not installed.

    TypeScript 7 and later ship their own language server (`tsc --lsp --stdio`), which is preferred;
    older projects use typescript-language-server, which needs a TypeScript 5 or 6 install."""
    if spec.key in cache:
        return cache[spec.key]
    found: tuple[str, tuple[str, ...]] | None = None
    if spec.key == "typescript" and spec.command[0] == "typescript-language-server":
        local = root / "node_modules" / ".bin" / ("tsc.cmd" if sys.platform == "win32" else "tsc")
        for tsc in [str(local) if local.is_file() else None, which("tsc")]:
            if tsc and _tsc_major(tsc) >= 7:
                found = (tsc, ("--lsp", "--stdio"))
                break
    if found is None:
        exe = which(spec.command[0])
        if exe:
            found = (exe, spec.command[1:])
    cache[spec.key] = found
    return found


def load_specs(config: Path = USER_CONFIG) -> list[ServerSpec]:
    """Built-in servers, with commands overridden or added from ~/.pcoder/lsp.json:
    {"python": {"command": ["pylsp"]}, "zig": {"command": ["zls"], "extensions": [".zig"]}}"""
    specs = {s.key: s for s in BUILTIN_SERVERS}
    try:
        data = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
    except (OSError, ValueError):
        data = {}
    if isinstance(data, dict):
        for key, entry in data.items():
            if not isinstance(entry, dict):
                continue
            command = entry.get("command")
            if not (isinstance(command, list) and command and all(isinstance(c, str) for c in command)):
                continue
            base = specs.get(key)
            exts = entry.get("extensions")
            extensions = tuple(exts) if isinstance(exts, list) else (base.extensions if base else ())
            if not extensions:
                continue
            specs[key] = ServerSpec(key, tuple(command), extensions,
                                    base.install if base else "see your server's documentation",
                                    base.language_ids if base else {},
                                    entry.get("language_id") or (base.default_language_id if base else key))
    return list(specs.values())


def find_tsserver(root: Path, executable: str) -> str | None:
    """typescript-language-server needs a TypeScript install: the project's own, else a global one."""
    candidates = [root / "node_modules" / "typescript" / "lib" / "tsserver.js",
                  Path(executable).resolve().parent / "node_modules" / "typescript" / "lib" / "tsserver.js",
                  LSP_BIN_DIR.parent / "typescript" / "lib" / "tsserver.js"]
    appdata = os.environ.get("APPDATA")
    if appdata:
        candidates.append(Path(appdata) / "npm" / "node_modules" / "typescript" / "lib" / "tsserver.js")
    for c in candidates:
        if c.is_file():
            return str(c)
    npm = shutil.which("npm")
    if npm:
        try:
            out = subprocess.run([npm, "root", "-g"], capture_output=True, text=True, timeout=20,
                                 check=False).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
        candidate = Path(out) / "typescript" / "lib" / "tsserver.js"
        if out and candidate.is_file():
            return str(candidate)
    return None


# ----- positions and text ------------------------------------------------------------------

_EOL = re.compile(r"\r\n|\n|\r")


def path_to_uri(path: Path) -> str:
    text = path.resolve().as_posix()
    return "file://" + quote(text if text.startswith("/") else "/" + text, safe="/:@")


def uri_to_path(uri: str) -> Path:
    parsed = urlparse(uri)
    raw = unquote(parsed.path)
    if sys.platform == "win32":
        if re.match(r"^/[A-Za-z]:", raw):  # file:///c%3A/dir -> c:/dir
            raw = raw[1:]
        elif parsed.netloc:  # file://server/share/dir
            raw = f"//{parsed.netloc}{raw}"
    return Path(raw)


def uri_key(uri: str) -> str:
    """One spelling per file: servers write the same URI differently (c%3A vs C:, case)."""
    return os.path.normcase(str(uri_to_path(uri)))


def utf16_len(text: str) -> int:
    return sum(2 if ord(ch) > 0xFFFF else 1 for ch in text)


def column_to_utf16(line: str, column: int) -> int:
    """A 0-based character column in a line -> a UTF-16 offset."""
    return utf16_len(line[:max(column, 0)])


def utf16_to_column(line: str, offset: int) -> int:
    """A UTF-16 offset -> a 0-based character column (clamped to the line)."""
    units = 0
    for i, ch in enumerate(line):
        if units >= offset:
            return i
        units += 2 if ord(ch) > 0xFFFF else 1
    return len(line)


def line_starts(text: str) -> list[int]:
    starts = [0]
    starts.extend(m.end() for m in _EOL.finditer(text))
    return starts


def apply_text_edits(text: str, edits: list[dict[str, Any]]) -> str:
    """Apply LSP TextEdits (all ranges refer to the original text). Line endings are untouched."""
    starts = line_starts(text)

    def offset(pos: dict[str, Any]) -> int:
        line = int(pos["line"])
        if line >= len(starts):
            return len(text)
        begin = starts[line]
        end = starts[line + 1] if line + 1 < len(starts) else len(text)
        body = text[begin:end]
        body = body.rstrip("\r\n")
        return begin + utf16_to_column(body, int(pos["character"]))

    spans = sorted(((offset(e["range"]["start"]), offset(e["range"]["end"]), e.get("newText", ""))
                    for e in edits), key=lambda t: (t[0], t[1]))
    for (_, a_end, _), (b_start, _, _) in itertools.pairwise(spans):
        if b_start < a_end:
            raise LspError("the server returned overlapping edits")
    out = text
    for start, end, new in reversed(spans):
        out = out[:start] + new + out[end:]
    return out


# ----- the client --------------------------------------------------------------------------


class _Pending:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: Any = None
        self.error: dict[str, Any] | None = None


class LspClient:
    """One running language server. All methods are synchronous and thread-safe."""

    def __init__(self, spec: ServerSpec, executable: str, root: Path,
                 args: tuple[str, ...] | None = None) -> None:
        self.spec = spec
        self.root = root
        self._exe = executable
        self._args = spec.command[1:] if args is None else args
        self._proc: subprocess.Popen[bytes] | None = None
        self._write_lock = threading.Lock()
        self.lock = threading.RLock()  # callers hold this across sync + request
        self._pending: dict[int, _Pending] = {}
        self._next_id = 1
        self._opened: dict[str, tuple[int, str]] = {}  # uri -> (version, text)
        self._mtimes: dict[str, int] = {}
        self.diagnostics: dict[str, list[dict[str, Any]]] = {}
        self._diag_events: dict[str, threading.Event] = {}
        self.capabilities: dict[str, Any] = {}
        self._stderr_tail = ""
        self.alive = False

    # ----- process --------------------------------------------------------------------------

    def start(self) -> None:
        cmd = [self._exe, *self._args]
        creation = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            self._proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                cwd=str(self.root), creationflags=creation,
                start_new_session=(sys.platform != "win32"))
        except OSError as exc:
            raise LspError(f"could not start {self.spec.command[0]}: {exc}") from exc
        self.alive = True
        threading.Thread(target=self._read_loop, daemon=True, name=f"lsp-{self.spec.key}").start()
        threading.Thread(target=self._stderr_loop, daemon=True, name=f"lsp-err-{self.spec.key}").start()
        uri = path_to_uri(self.root)
        result = self.request("initialize", {
            "processId": os.getpid(),
            "clientInfo": {"name": "pcoder"},
            "rootUri": uri,
            "rootPath": str(self.root),
            "initializationOptions": self._init_options(),
            "workspaceFolders": [{"uri": uri, "name": self.root.name}],
            "capabilities": {
                "workspace": {"workspaceFolders": True, "configuration": True,
                              "applyEdit": False, "symbol": {},
                              "didChangeWatchedFiles": {"dynamicRegistration": False}},
                "window": {"workDoneProgress": True},
                "textDocument": {
                    "synchronization": {"didSave": False},
                    "hover": {"contentFormat": ["markdown", "plaintext"]},
                    "definition": {"linkSupport": True},
                    "typeDefinition": {"linkSupport": True},
                    "implementation": {"linkSupport": True},
                    "references": {},
                    "documentSymbol": {"hierarchicalDocumentSymbolSupport": True},
                    "rename": {"prepareSupport": False},
                    "publishDiagnostics": {"relatedInformation": False},
                    "diagnostic": {"dynamicRegistration": False},
                },
            },
        }, timeout=INIT_TIMEOUT)
        self.capabilities = (result or {}).get("capabilities", {}) if isinstance(result, dict) else {}
        self.notify("initialized", {})

    def _init_options(self) -> dict[str, Any]:
        if self.spec.key == "typescript" and "--lsp" not in self._args:
            tsserver = find_tsserver(self.root, self._exe)
            if tsserver:
                return {"tsserver": {"path": tsserver}}
        return {}

    def stop(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            if self.alive and proc.poll() is None:
                try:
                    self.request("shutdown", None, timeout=3)
                    self.notify("exit", None)
                except LspError:
                    pass
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)  # type: ignore[arg-type]
        finally:
            if proc.poll() is None:
                _kill_tree(proc)  # type: ignore[arg-type]
            self.alive = False
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                try:
                    if stream:
                        stream.close()
                except OSError:
                    pass

    # ----- wire protocol --------------------------------------------------------------------

    def _send(self, message: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            self.alive = False
            raise LspError(f"{self.spec.command[0]} is not running" + self._stderr_hint())
        body = json.dumps(message, separators=(",", ":")).encode("utf-8")
        data = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
        with self._write_lock:
            try:
                proc.stdin.write(data)
                proc.stdin.flush()
            except OSError as exc:
                self.alive = False
                raise LspError(f"{self.spec.command[0]} closed its input: {exc}") from exc

    def notify(self, method: str, params: Any) -> None:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self._send(message)

    def request(self, method: str, params: Any, timeout: float = REQUEST_TIMEOUT) -> Any:
        with self._write_lock:
            rid = self._next_id
            self._next_id += 1
        pending = _Pending()
        self._pending[rid] = pending
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            message["params"] = params
        try:
            self._send(message)
            if not pending.event.wait(timeout):
                raise LspError(f"{method} timed out after {timeout:.0f}s; the server may still be "
                               "indexing the project, try again in a moment")
        finally:
            self._pending.pop(rid, None)
        if pending.error is not None:
            raise LspError(f"{method} failed: {pending.error.get('message', pending.error)}")
        return pending.result

    def _read_message(self, stream: Any) -> dict[str, Any] | None:
        length = None
        while True:
            line = stream.readline()
            if not line:
                return None
            line = line.strip()
            if not line:
                break
            name, _, value = line.decode("ascii", "replace").partition(":")
            if name.lower() == "content-length":
                length = int(value.strip())
        if length is None or length > MAX_MESSAGE_BYTES:
            return None
        body = stream.read(length)
        if len(body) < length:
            return None
        try:
            parsed = json.loads(body.decode("utf-8"))
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}

    def _read_loop(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        try:
            while True:
                message = self._read_message(proc.stdout)
                if message is None:
                    break
                try:
                    self._dispatch(message)
                except Exception:
                    log.exception("lsp message handling failed")
        except (OSError, ValueError):
            pass
        finally:
            self.alive = False
            for pending in list(self._pending.values()):
                pending.error = {"message": f"{self.spec.command[0]} exited" + self._stderr_hint()}
                pending.event.set()

    def _stderr_loop(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stderr is not None
        try:
            for raw in iter(proc.stderr.readline, b""):
                self._stderr_tail = (self._stderr_tail + raw.decode("utf-8", "replace"))[-1500:]
        except (OSError, ValueError):
            pass

    def _stderr_hint(self) -> str:
        tail = self._stderr_tail.strip()
        return f" ({tail[-300:]})" if tail else ""

    def _dispatch(self, message: dict[str, Any]) -> None:
        if "method" in message:
            method = message["method"]
            params = message.get("params")
            if "id" in message:
                self._answer_server_request(message["id"], method, params)
            elif method == "textDocument/publishDiagnostics" and isinstance(params, dict):
                uri = uri_key(params.get("uri", ""))
                self.diagnostics[uri] = params.get("diagnostics") or []
                event = self._diag_events.get(uri)
                if event:
                    event.set()
            return
        pending = self._pending.get(message.get("id"))  # type: ignore[arg-type]
        if pending is None:
            return
        if "error" in message:
            pending.error = message["error"] if isinstance(message["error"], dict) else {"message": str(message["error"])}
        else:
            pending.result = message.get("result")
        pending.event.set()

    def _answer_server_request(self, rid: Any, method: str, params: Any) -> None:
        result: Any = None
        error: dict[str, Any] | None = None
        if method == "workspace/configuration":
            items = (params or {}).get("items", []) if isinstance(params, dict) else []
            result = [self._configuration(i.get("section", "")) for i in items]
        elif method == "workspace/workspaceFolders":
            result = [{"uri": path_to_uri(self.root), "name": self.root.name}]
        elif method in ("client/registerCapability", "client/unregisterCapability",
                        "window/workDoneProgress/create", "window/showMessageRequest",
                        "workspace/diagnostic/refresh", "workspace/inlayHint/refresh",
                        "workspace/semanticTokens/refresh", "workspace/codeLens/refresh"):
            result = None
        else:
            error = {"code": -32601, "message": f"method not supported: {method}"}
        reply: dict[str, Any] = {"jsonrpc": "2.0", "id": rid}
        if error:
            reply["error"] = error
        else:
            reply["result"] = result
        try:
            self._send(reply)
        except LspError:
            pass

    def _configuration(self, section: str) -> Any:
        if section == "python":
            for candidate in (".venv/Scripts/python.exe", ".venv/bin/python", "venv/Scripts/python.exe",
                              "venv/bin/python"):
                py = self.root / candidate
                if py.is_file():
                    return {"pythonPath": str(py)}
            return {}
        if section in ("python.analysis", "pyright", "gopls", "typescript", "javascript"):
            return {}
        return None

    # ----- documents ------------------------------------------------------------------------

    def language_id(self, path: Path) -> str:
        return self.spec.language_ids.get(path.suffix.lower(), self.spec.default_language_id)

    def sync(self, path: Path) -> str:
        """Make sure the server has the file's current contents on disk; returns its URI."""
        uri = path_to_uri(path)
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise LspError(f"cannot read {path.name}: {exc}") from exc
        known = self._opened.get(uri)
        key = uri_key(uri)
        if known is None:
            self._diag_events[key] = threading.Event()
            self.diagnostics.pop(key, None)
            self._opened[uri] = (1, text)
            self.notify("textDocument/didOpen", {"textDocument": {
                "uri": uri, "languageId": self.language_id(path), "version": 1, "text": text}})
        elif known[1] != text:
            version = known[0] + 1
            self._diag_events[key] = threading.Event()
            self._opened[uri] = (version, text)
            self.notify("textDocument/didChange", {
                "textDocument": {"uri": uri, "version": version},
                "contentChanges": [{"text": text}]})
        return uri

    def notify_changed_on_disk(self, paths: list[Path]) -> None:
        """Tell the server about files the agent edited that it did not open itself."""
        changes = []
        for p in paths:
            try:
                mtime = p.stat().st_mtime_ns
            except OSError:
                continue
            uri = path_to_uri(p)
            if self._mtimes.get(uri) != mtime:
                self._mtimes[uri] = mtime
                if uri in self._opened:
                    self.sync(p)
                else:
                    changes.append({"uri": uri, "type": 2})
        if changes:
            self.notify("workspace/didChangeWatchedFiles", {"changes": changes})

    def wait_diagnostics(self, path: Path, timeout: float = DIAGNOSTIC_WAIT) -> list[dict[str, Any]]:
        """The server's current diagnostics for one file (pull model when supported)."""
        uri = self.sync(path)
        if self.capabilities.get("diagnosticProvider"):
            try:
                result = self.request("textDocument/diagnostic", {"textDocument": {"uri": uri}},
                                      timeout=timeout)
                if isinstance(result, dict) and isinstance(result.get("items"), list):
                    return result["items"]
            except LspError as exc:
                log.info("pull diagnostics failed, falling back to push: %s", exc)
        key = uri_key(uri)
        event = self._diag_events.setdefault(key, threading.Event())
        event.wait(timeout)
        time.sleep(0.4)  # servers often publish a second, fuller batch right after the first
        return self.diagnostics.get(key, [])


# ----- the manager -------------------------------------------------------------------------


class LspManager:
    """Starts the right language server for a file, on demand, and keeps it for the session."""

    def __init__(self, root: Path, config: Path = USER_CONFIG) -> None:
        self.root = root.resolve()
        self.specs = load_specs(config)
        self._clients: dict[str, LspClient] = {}
        self._failed: dict[str, str] = {}
        self._resolved: dict[str, tuple[str, tuple[str, ...]] | None] = {}
        self._lock = threading.Lock()

    def installed(self) -> dict[str, str]:
        """server key -> executable, for the servers found on this machine. Only PATH lookups:
        the exact command (for TypeScript, which server) is worked out when one is started."""
        out = {}
        for spec in self.specs:
            resolved = self._resolved.get(spec.key)
            if resolved:
                out[spec.key] = resolved[0]
                continue
            exe = which(spec.command[0])
            if exe is None and spec.key == "typescript":
                local = self.root / "node_modules" / ".bin" / ("tsc.cmd" if sys.platform == "win32" else "tsc")
                exe = str(local) if local.is_file() else which("tsc")
            if exe:
                out[spec.key] = exe
        return out

    def status(self) -> str:
        found = self.installed()
        lines = []
        for spec in self.specs:
            if spec.key in found:
                state = "running" if (c := self._clients.get(spec.key)) and c.alive else "installed"
                lines.append(f"  {spec.key:<11} {state}  ({found[spec.key]})")
            else:
                lines.append(f"  {spec.key:<11} not installed - {spec.install}")
        return "\n".join(lines)

    def spec_for(self, path: Path) -> ServerSpec | None:
        suffix = path.suffix.lower()
        for spec in self.specs:
            if suffix in spec.extensions:
                return spec
        return None

    def client_for(self, path: Path) -> LspClient:
        spec = self.spec_for(path)
        if spec is None:
            raise LspError(f"no language server is configured for {path.suffix or path.name} files")
        with self._lock:
            client = self._clients.get(spec.key)
            if client is not None and client.alive:
                return client
            if spec.key in self._failed and client is None:
                raise LspError(self._failed[spec.key])
            found = resolve_command(spec, self.root, self._resolved)
            if found is None:
                raise LspError(f"{spec.command[0]} is not installed. Install it with: {spec.install}. "
                               "Until then use find_definition / find_references (the code index).")
            if client is not None:  # it crashed: start a fresh one (once per call)
                client.stop()
            fresh = LspClient(spec, found[0], self.root, found[1])
            try:
                fresh.start()
            except LspError as exc:
                fresh.stop()
                self._failed[spec.key] = str(exc)
                raise
            self._clients[spec.key] = fresh
            return fresh

    def close(self) -> None:
        for client in list(self._clients.values()):
            client.stop()
        self._clients.clear()
