"""update_context: the agent's own notes about a project, kept in PCODER.md in the project root.

The file is read into the system prompt at the start of every conversation, so facts learned once
(how to run the tests, which folder holds what, a convention the user stated) are not rediscovered.
It is plain markdown that the user can read and edit.
"""

from __future__ import annotations

import re

from pcoder.security import redact
from pcoder.tools.workspace import Workspace, WorkspaceError

FILE_NAME = "PCODER.md"
MAX_FILE_CHARS = 5000  # the prompt loads at most this much, so refuse to grow past it
MAX_SECTION_CHARS = 1500
HEADER = "# Project notes kept by pcoder\n\n(Edit freely. pcoder adds short facts here.)\n"
_HEADING = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


def _split(text: str) -> tuple[str, list[tuple[str, str]]]:
    """(preamble, [(heading, body)...]) for the '## ' sections of a notes file."""
    matches = list(_HEADING.finditer(text))
    if not matches:
        return text, []
    sections = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections.append((m.group(1), text[m.end():end].strip("\n")))
    return text[:matches[0].start()], sections


def _join(preamble: str, sections: list[tuple[str, str]]) -> str:
    parts = [preamble.rstrip("\n") + "\n"] if preamble.strip() else []
    for heading, body in sections:
        parts.append(f"## {heading}\n{body.strip(chr(10))}\n")
    return "\n".join(parts)


def update_context(ws: Workspace, heading: str, content: str, append: bool = False) -> str:
    heading = " ".join(heading.split())
    if not heading or len(heading) > 60 or heading.startswith("#"):
        raise WorkspaceError("heading must be a short plain title such as 'Commands' or 'Conventions'")
    content = redact(content).strip()
    if len(content) > MAX_SECTION_CHARS:
        raise WorkspaceError(f"keep each section under {MAX_SECTION_CHARS} characters; summarise")
    path = ws.resolve(FILE_NAME)
    current = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else HEADER
    preamble, sections = _split(current)
    index = next((i for i, (h, _) in enumerate(sections) if h.lower() == heading.lower()), None)
    if index is None:
        if not content:
            return f"no section named {heading!r}; nothing to remove"
        sections.append((heading, content))
        action = "added"
    elif not content:
        del sections[index]
        action = "removed"
    elif append:
        old_heading, old_body = sections[index]
        if content not in old_body:
            sections[index] = (old_heading, (old_body + "\n" + content).strip("\n"))
        action = "extended"
    else:
        sections[index] = (sections[index][0], content)
        action = "replaced"
    text = _join(preamble or HEADER, sections)
    if len(text) > MAX_FILE_CHARS:
        raise WorkspaceError(f"{FILE_NAME} would exceed {MAX_FILE_CHARS} characters; shorten or "
                             "remove an older section first (pass empty content to remove one)")
    ws.write_text(FILE_NAME, text)
    return (f"{action} section {heading!r} in {FILE_NAME} ({len(text)} of {MAX_FILE_CHARS} chars). "
            "It is loaded into the prompt in new conversations.")
