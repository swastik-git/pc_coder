"""Model-facing language server tools: `lsp` (read-only queries) and `rename_symbol` (edits files)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from pcoder.lsp import (
    LspClient,
    LspError,
    LspManager,
    apply_text_edits,
    column_to_utf16,
    uri_to_path,
    utf16_to_column,
)
from pcoder.tools.workspace import (
    SKIP_DIRS,
    Workspace,
    WorkspaceError,
    _write_bytes_text,
    cap_output,
)

ACTIONS = ("hover", "definition", "type_definition", "implementation", "references", "symbols",
           "diagnostics")
MAX_RESULTS = 80
SEVERITY = {1: "error", 2: "warning", 3: "info", 4: "hint"}
SYMBOL_KINDS = {
    1: "file", 2: "module", 3: "namespace", 4: "package", 5: "class", 6: "method", 7: "property",
    8: "field", 9: "constructor", 10: "enum", 11: "interface", 12: "function", 13: "variable",
    14: "constant", 15: "string", 16: "number", 17: "boolean", 18: "array", 19: "object", 20: "key",
    21: "null", 22: "enum member", 23: "struct", 24: "event", 25: "operator", 26: "type parameter",
}
_IDENT = re.compile(r"\w+")
# Words that start a declaration; when no symbol is named, the name after them is meant.
_DECLARATION_WORDS = frozenset({
    "def", "class", "func", "function", "fn", "fun", "const", "let", "var", "val", "type", "interface",
    "struct", "enum", "trait", "impl", "export", "default", "async", "await", "public", "private",
    "protected", "static", "final", "abstract", "pub", "mod", "package", "import", "from", "return",
    "override", "readonly", "extern", "unsafe", "get", "set"})


class LspTools:
    def __init__(self, ws: Workspace, manager: LspManager) -> None:
        self.ws = ws
        self.manager = manager

    # ----- helpers --------------------------------------------------------------------------

    def _prepare(self, path: str) -> tuple[Path, LspClient]:
        target = self.ws.resolve(path)
        if not target.is_file():
            raise WorkspaceError(f"not a file: {path}")
        client = self.manager.client_for(target)
        # Edits made by the agent in other files must reach the server before it answers.
        client.notify_changed_on_disk([self.ws.root / p for p in sorted(self.ws.session_touched)])
        return target, client

    @staticmethod
    def _position(text: str, line: int | None, column: int | None, symbol: str | None,
                  occurrence: int = 1) -> dict[str, int]:
        lines = text.splitlines()
        if not line or line < 1 or line > max(len(lines), 1):
            raise WorkspaceError(f"line must be between 1 and {max(len(lines), 1)}")
        body = lines[line - 1] if lines else ""
        if symbol:
            starts = [m.start() for m in re.finditer(r"(?<!\w)" + re.escape(symbol) + r"(?!\w)", body)]
            if not starts:
                raise WorkspaceError(f"'{symbol}' does not appear on line {line}: {body.strip()[:120]!r}")
            col0 = starts[min(max(occurrence, 1), len(starts)) - 1]
        elif column and column >= 1:
            col0 = min(column - 1, len(body))
        else:
            words = list(_IDENT.finditer(body))
            chosen = next((w for w in words if w.group(0) not in _DECLARATION_WORDS), None)
            first = chosen or (words[0] if words else None)
            col0 = first.start() if first else 0
        return {"line": line - 1, "character": column_to_utf16(body, col0)}

    def _show(self, uri: str, rng: dict[str, Any]) -> str:
        path = uri_to_path(uri)
        try:
            rel = self.ws.rel(path.resolve())
        except ValueError:
            rel = str(path)  # outside the project (standard library, dependency)
        start = rng.get("start", {})
        line = int(start.get("line", 0))
        snippet = ""
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line < len(lines):
                snippet = lines[line].strip()[:160]
                col = utf16_to_column(lines[line], int(start.get("character", 0)))
            else:
                col = 0
        except OSError:
            col = 0
        return f"{rel}:{line + 1}:{col + 1}  {snippet}".rstrip()

    def _locations(self, result: Any) -> str:
        if not result:
            return "no result"
        items = result if isinstance(result, list) else [result]
        out = []
        for item in items[:MAX_RESULTS]:
            if "targetUri" in item:  # LocationLink
                out.append(self._show(item["targetUri"], item.get("targetSelectionRange")
                                      or item.get("targetRange", {})))
            else:
                out.append(self._show(item.get("uri", ""), item.get("range", {})))
        more = f"\n... {len(items) - MAX_RESULTS} more" if len(items) > MAX_RESULTS else ""
        return "\n".join(out) + more

    @staticmethod
    def _markup(contents: Any) -> str:
        if isinstance(contents, str):
            return contents
        if isinstance(contents, dict):
            return str(contents.get("value", ""))
        if isinstance(contents, list):
            return "\n".join(LspTools._markup(c) for c in contents)
        return ""

    def _symbols(self, items: list[dict[str, Any]], depth: int = 0) -> list[str]:
        lines = []
        for sym in items:
            kind = SYMBOL_KINDS.get(sym.get("kind", 0), "symbol")
            if depth and kind in ("variable", "constant") and "location" not in sym:
                continue  # locals and parameters would drown the outline
            if "location" in sym:  # SymbolInformation (workspace symbols, older servers)
                where = self._show(sym["location"]["uri"], sym["location"].get("range", {}))
                container = f" in {sym['containerName']}" if sym.get("containerName") else ""
                lines.append(f"{where.split('  ')[0]}  {kind} {sym['name']}{container}")
            else:
                rng = sym.get("selectionRange") or sym.get("range") or {}
                line = int(rng.get("start", {}).get("line", 0)) + 1
                detail = f"  {sym['detail']}" if sym.get("detail") else ""
                lines.append(f"{'  ' * depth}L{line:<6} {kind:<10} {sym['name']}{detail}")
                lines.extend(self._symbols(sym.get("children") or [], depth + 1))
        return lines

    def _diagnostics(self, target: Path, client: LspClient) -> str:
        items = client.wait_diagnostics(target)
        rel = self.ws.rel(target)
        if not items:
            return f"{rel}: no problems reported by the language server"
        lines = []
        for d in sorted(items, key=lambda d: (d["range"]["start"]["line"], d["range"]["start"]["character"])):
            start = d["range"]["start"]
            code = f" [{d['code']}]" if d.get("code") not in (None, "") else ""
            source = f"{d['source']}: " if d.get("source") else ""
            lines.append(f"{rel}:{start['line'] + 1}:{start['character'] + 1} "
                         f"{SEVERITY.get(d.get('severity', 1), 'error')}{code} {source}"
                         f"{str(d.get('message', '')).strip()}")
        return "\n".join(lines[:MAX_RESULTS])

    # ----- the read-only tool ---------------------------------------------------------------

    def query(self, a: dict[str, Any]) -> str:
        action = str(a.get("action", ""))
        if action not in ACTIONS:
            raise WorkspaceError(f"action must be one of: {', '.join(ACTIONS)}")
        try:
            if action == "symbols" and not a.get("path"):
                return self._workspace_symbols(a)
            if not a.get("path"):
                raise WorkspaceError("path is required: the file to ask about (for example "
                                     "path='calc.py', line=3, symbol='add')")
            target, client = self._prepare(a["path"])
            with client.lock:
                uri = client.sync(target)
                if action == "diagnostics":
                    return self._diagnostics(target, client)
                if action == "symbols":
                    result = client.request("textDocument/documentSymbol", {"textDocument": {"uri": uri}})
                    lines = self._symbols(result or [])
                    return "\n".join(lines[:MAX_RESULTS * 3]) or "no symbols"
                text = target.read_text(encoding="utf-8", errors="replace")
                pos = self._position(text, a.get("line"), a.get("column"), a.get("symbol"),
                                     int(a.get("occurrence") or 1))
                params = {"textDocument": {"uri": uri}, "position": pos}
                if action == "hover":
                    result = client.request("textDocument/hover", params)
                    body = self._markup((result or {}).get("contents")) if result else ""
                    return cap_output(body.strip(), 3000) or "no information at that position"
                if action == "references":
                    params["context"] = {"includeDeclaration": True}
                    return self._locations(client.request("textDocument/references", params))
                method = {"definition": "textDocument/definition",
                          "type_definition": "textDocument/typeDefinition",
                          "implementation": "textDocument/implementation"}[action]
                return self._locations(client.request(method, params))
        except LspError as exc:
            return f"language server: {exc}"

    def _workspace_symbols(self, a: dict[str, Any]) -> str:
        query = str(a.get("query") or a.get("symbol") or "").strip()
        if not query:
            raise WorkspaceError("give a path (symbols in a file) or a query (symbols in the project)")
        candidate = self._any_source()
        if candidate is None:
            return "no source file found to pick a language server"
        client = self.manager.client_for(candidate)
        with client.lock:
            result = client.request("workspace/symbol", {"query": query})
        lines = self._symbols(result or [])
        return "\n".join(lines[:MAX_RESULTS]) or f"no symbols matching '{query}'"

    def _any_source(self) -> Path | None:
        """A source file of an installed language, to pick a server for project-wide search.
        Skipped folders (node_modules, .git, build output ...) are never entered, so this stays
        fast in large JavaScript repositories."""
        installed = set(self.manager.installed())
        wanted = {ext: spec.key for spec in self.manager.specs if spec.key in installed
                  for ext in spec.extensions}
        if not wanted:
            return None
        for dirpath, dirnames, filenames in os.walk(self.ws.root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
            for name in sorted(filenames):
                if os.path.splitext(name)[1].lower() in wanted:
                    return Path(dirpath, name)
        return None

    # ----- rename ---------------------------------------------------------------------------

    def rename(self, a: dict[str, Any]) -> str:
        new_name = str(a.get("new_name", "")).strip()
        if not re.fullmatch(r"[\w$]+", new_name):
            raise WorkspaceError("new_name must be a plain identifier")
        try:
            target, client = self._prepare(a["path"])
            with client.lock:
                uri = client.sync(target)
                text = target.read_text(encoding="utf-8", errors="replace")
                pos = self._position(text, a.get("line"), a.get("column"), a.get("symbol"),
                                     int(a.get("occurrence") or 1))
                edit = client.request("textDocument/rename", {
                    "textDocument": {"uri": uri}, "position": pos, "newName": new_name})
        except LspError as exc:
            return f"language server: {exc}"
        if not edit:
            return "the server could not rename the symbol at that position"
        per_file = self._collect(edit)
        if not per_file:
            return "nothing to change"
        # Validate every file first so a bad path never leaves the rename half-applied.
        plan: list[tuple[Path, str, int]] = []
        for path, edits in per_file.items():
            resolved = self.ws.resolve(str(path))  # refuses files outside the project
            if not resolved.is_file():
                raise WorkspaceError(f"edit targets a file that does not exist: {path}")
            try:
                original = resolved.read_bytes().decode("utf-8")
            except UnicodeDecodeError as exc:
                raise WorkspaceError(f"{path.name} is not UTF-8; rename refused") from exc
            plan.append((resolved, apply_text_edits(original, edits), len(edits)))
        if a.get("preview"):
            return "would change: " + ", ".join(f"{self.ws.rel(p)} ({n})" for p, _, n in plan)
        for path, new_text, _ in plan:
            _write_bytes_text(path, new_text)
            self.ws._mark(self.ws.rel(path))
        total = sum(n for _, _, n in plan)
        return (f"renamed to {new_name}: {total} edits in {len(plan)} files: "
                + ", ".join(self.ws.rel(p) for p, _, _ in plan))

    @staticmethod
    def _collect(edit: dict[str, Any]) -> dict[Path, list[dict[str, Any]]]:
        per_file: dict[Path, list[dict[str, Any]]] = {}
        for uri, edits in (edit.get("changes") or {}).items():
            per_file.setdefault(uri_to_path(uri), []).extend(edits)
        for change in edit.get("documentChanges") or []:
            if "textDocument" in change and "edits" in change:
                per_file.setdefault(uri_to_path(change["textDocument"]["uri"]), []).extend(change["edits"])
            elif change.get("kind") in ("create", "rename", "delete"):
                raise WorkspaceError("this rename needs file operations, which pcoder does not apply")
        return per_file
