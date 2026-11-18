"""Code-aware tools: outline, definitions, references, symbol and description search, imports."""

from __future__ import annotations

import json
import re
from pathlib import PurePosixPath

from pcoder.codeintel.index import CodeIndex, Hit
from pcoder.codeintel.parsers import EXTENSIONS
from pcoder.codeintel.semantic import EmbeddingError, SemanticSearch
from pcoder.tools.workspace import Workspace, WorkspaceError

MAX_OUTLINE = 300
MAX_REFERENCES = 80
ENTRY_POINTS = ("main.go", "__main__.py", "main.py", "app.py", "manage.py", "index.js", "index.ts",
                "server.js", "server.ts", "app.js", "app.ts", "cli.py", "main.rs", "Main.java")


class CodeTools:
    def __init__(self, ws: Workspace, index: CodeIndex, semantic: SemanticSearch | None = None) -> None:
        self.ws = ws
        self.index = index
        self.semantic = semantic

    def outline(self, path: str) -> str:
        target = self.ws.rel(self.ws.resolve(path))
        symbols = self.index.outline(target)
        lang = self.index.language_of(target)
        if lang is None:
            known = ", ".join(sorted({e.lstrip('.') for e in EXTENSIONS}))
            return f"{target}: not an indexed source file (supported extensions: {known})"
        if not symbols:
            return f"{target} ({lang}): no functions, classes or types found"
        lines = [f"{target} ({lang}, {len(symbols)} symbols)"]
        for s in symbols[:MAX_OUTLINE]:
            indent = "    " if s.parent else "  "
            span = f"{s.line}-{s.end_line}" if s.end_line > s.line else f"{s.line}"
            lines.append(f"{indent}L{span:<9} {s.kind:<9} {s.name}   {s.signature}")
        if len(symbols) > MAX_OUTLINE:
            lines.append(f"... {len(symbols) - MAX_OUTLINE} more")
        return "\n".join(lines)

    def definition(self, name: str) -> str:
        hits = self.index.find_definition(name.strip())
        if not hits:
            return (f"no definition of '{name}' found in the index; try search_symbols for similar "
                    "names or find_references for text matches")
        return "\n".join(h.line_text() for h in hits[:20]) + (
            f"\n... {len(hits) - 20} more" if len(hits) > 20 else "")

    def references(self, name: str, glob: str = "*") -> str:
        leaf = name.strip().rpartition(".")[2]
        if not re.fullmatch(r"\w+", leaf):
            raise WorkspaceError("give a plain identifier such as parse_config or Server")
        defined = {(h.path, h.symbol.line) for h in self.index.find_definition(name.strip())}
        raw = self.ws.search(rf"\b{re.escape(leaf)}\b", glob)
        if raw == "no matches":
            return f"no references to '{leaf}' found"
        out: list[str] = []
        for line in raw.splitlines():
            m = re.match(r"^(.*?):(\d+): ", line)
            mark = "  (definition)" if m and (m.group(1), int(m.group(2))) in defined else ""
            out.append(line + mark)
        extra = f"\n... {len(out) - MAX_REFERENCES} more" if len(out) > MAX_REFERENCES else ""
        return "\n".join(out[:MAX_REFERENCES]) + extra

    @staticmethod
    def _format(hits: list[Hit]) -> str:
        return "\n".join(h.line_text() for h in hits)

    def symbols(self, query: str) -> str:
        hits = self.index.search_symbols(query)
        return self._format(hits) if hits else f"no symbols matching '{query}'"

    def find_code(self, query: str) -> str:
        note = ""
        hits: list[Hit] | None = None
        if self.semantic is not None and self.semantic.disabled_reason is None:
            try:
                hits, note = self.semantic.search(query)
            except EmbeddingError as exc:
                # Keyword search still works; stop trying embeddings for this session.
                self.semantic.disabled_reason = str(exc)
                note = f"(semantic search unavailable, using keywords only: {exc})"
        elif self.semantic is not None:
            note = f"(keywords only: {self.semantic.disabled_reason})"
        if not hits:
            hits = self.index.find_code(query)
        body = self._format(hits) if hits else f"nothing in the index matches '{query}'"
        return f"{body}\n{note}".rstrip()

    def related(self, path: str) -> str:
        target = self.ws.rel(self.ws.resolve(path))
        imported, importers = self.index.related(target)
        if self.index.language_of(target) is None:
            return f"{target}: not an indexed source file"
        return (f"{target}\nimports (local files): {', '.join(imported) or 'none'}\n"
                f"imported by: {', '.join(importers) or 'nothing found'}")

    def project_map(self) -> str:
        self.index.refresh()
        langs = self.index.languages()
        if not langs:
            return "no source files found"
        lines = ["source files: " + ", ".join(f"{lang} {n}" for lang, n in langs.items())]
        top = sorted({PurePosixPath(p).parts[0] + "/" for p in self.index.all_paths()
                      if len(PurePosixPath(p).parts) > 1})
        if top:
            lines.append("source folders: " + ", ".join(top[:30]))
        entries = [p for p in self.index.all_paths() if PurePosixPath(p).name in ENTRY_POINTS]
        package = self.ws.root / "package.json"
        if package.is_file():
            try:
                data = json.loads(package.read_text(encoding="utf-8"))
                if data.get("main"):
                    entries.append(f"package.json main -> {data['main']}")
                scripts = data.get("scripts") or {}
                if scripts:
                    lines.append("npm scripts: " + ", ".join(sorted(scripts)[:15]))
            except (OSError, ValueError):
                pass
        if entries:
            lines.append("entry points: " + ", ".join(sorted(entries)[:12]))
        busiest = self.index.top_files(8)
        if busiest:
            lines.append("most symbols: " + ", ".join(f"{p} ({n})" for p, n in busiest))
        return "\n".join(lines)
