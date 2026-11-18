"""Automatic context: when the user's message names files or functions that exist in the project,
attach their outlines so the agent does not spend steps finding them.

Signal-based (paths and exact symbol names), not guesswork: nothing is added unless the message
really mentions something in the index."""

from __future__ import annotations

import re
from collections.abc import Callable

from pcoder.codeintel.index import CodeIndex
from pcoder.security import fence
from pcoder.tools.workspace import Workspace, WorkspaceError

MAX_FILES = 3
MAX_SYMBOLS_PER_FILE = 25
MAX_DEFINITIONS = 6
MAX_CHARS = 2500
MAX_TOKENS = 300
_PATH = re.compile(r"[\w./\-]+\.[A-Za-z]{1,5}\b")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def make_hint(ws: Workspace, index: CodeIndex) -> Callable[[str], str]:
    def hint(message: str) -> str:
        index.refresh()
        files: list[str] = []
        for token in dict.fromkeys(_PATH.findall(message)):
            try:
                target = ws.resolve(token.strip("./\\") if token.startswith(("./", ".\\")) else token)
            except WorkspaceError:
                continue
            if target.is_file():
                rel = ws.rel(target)
                if index.language_of(rel) and rel not in files:
                    files.append(rel)
            if len(files) >= MAX_FILES:
                break
        words = list(dict.fromkeys(_WORD.findall(message)))[:MAX_TOKENS]
        defs = [h for h in index.definitions_for(set(words)) if h.path not in files][:MAX_DEFINITIONS]
        if not files and not defs:
            return ""
        lines = ["Auto-context (from names in the request; read the files before editing):"]
        for rel in files:
            symbols = index.outline(rel)[:MAX_SYMBOLS_PER_FILE]
            lines.append(f"{rel}: " + ("; ".join(f"L{s.line} {s.kind} {s.qualified}" for s in symbols)
                                       or "no symbols"))
        lines += [h.line_text() for h in defs]
        return fence("auto-context", "\n".join(lines)[:MAX_CHARS])

    return hint
