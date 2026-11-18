"""Skills: your own short playbooks, loaded on demand.

Put Markdown files in ~/.pcoder/skills/ (for example go-testing.md). The first non-empty line is
the description shown to the agent; the whole file is returned by load_skill. Skills are read
only from your own folder, never from a project, because a repository must not be able to add
instructions the agent trusts.
"""

from __future__ import annotations

import re
from pathlib import Path

SKILLS_DIR = Path.home() / ".pcoder" / "skills"
NAME = re.compile(r"^[A-Za-z0-9_-]{1,60}$")
MAX_SKILL_CHARS = 12_000
MAX_LISTED = 30


def _describe(text: str) -> str:
    for line in text.splitlines():
        cleaned = line.strip().lstrip("#").strip()
        if cleaned.lower().startswith("description:"):
            cleaned = cleaned.split(":", 1)[1].strip()
        if cleaned:
            return cleaned[:100]
    return "(no description)"


def list_skills(directory: Path = SKILLS_DIR) -> dict[str, str]:
    """name -> one-line description for every skill file."""
    if not directory.is_dir():
        return {}
    found: dict[str, str] = {}
    for path in sorted(directory.glob("*.md"))[:MAX_LISTED]:
        if NAME.match(path.stem):
            try:
                found[path.stem] = _describe(path.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
    return found


def read_skill(name: str, directory: Path = SKILLS_DIR) -> str | None:
    if not NAME.match(name.strip()):
        return None
    path = directory / f"{name.strip()}.md"
    try:
        return path.read_text(encoding="utf-8", errors="replace")[:MAX_SKILL_CHARS]
    except OSError:
        return None
