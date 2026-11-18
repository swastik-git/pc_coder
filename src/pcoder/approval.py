"""Shell command risk: only commands that can harm things outside normal work are asked about.

auto    -> runs without asking. This is the default: builds, tests, lints, installs into the
           project, local commits, file searches and everything else ordinary.
danger  -> asks the user first, and the prompt says why. Used for deleting files, pushing or
           publishing, discarding work, changing system packages or the whole machine, and
           piping downloads into a shell.

The list is pattern-based. It is a guide, not a sandbox: a command that hides its intent
inside a larger script can slip past it.
"""

from __future__ import annotations

import re
from typing import Literal

Tier = Literal["auto", "danger"]

# (pattern, reason). The first match decides. Patterns are case-insensitive where noted.
DANGER_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Deleting or overwriting files
    (re.compile(r"\brm\b", re.IGNORECASE), "deletes files"),
    (re.compile(r"\b(del|erase|rmdir|rd|unlink|shred)\b", re.IGNORECASE), "deletes files"),
    (re.compile(r"\bremove-item\b", re.IGNORECASE), "deletes files"),
    (re.compile(r"\bfind\b[^\n]*-delete\b"), "deletes files"),
    (re.compile(r"\b(rmtree|os\.remove|os\.unlink|rmsync|unlinksync|fs\.rm|filesystem\.delete|"
                r"file\.delete|filesystem::remove)\b", re.IGNORECASE),
     "deletes files from inside a script"),
    # Discarding work, pushing, publishing, logging in
    (re.compile(r"\bgit\s+push\b"), "pushes to a remote"),
    (re.compile(r"\bgit\s+(reset\s+--hard|clean\b|stash\s+(drop|clear)|restore\b|"
                r"checkout\s+(--\s|\.)|branch\s+-d|branch\s+-D)"),
     "discards uncommitted work or branches"),
    (re.compile(r"\b(npm|yarn|pnpm|bun)\s+(publish|login|adduser)\b"), "publishes or logs in"),
    (re.compile(r"\b(cargo\s+publish|twine\s+upload|gem\s+push|dotnet\s+nuget\s+push|"
                r"docker\s+push)\b"), "publishes a package or image"),
    # Global or system changes
    (re.compile(r"\b(npm|pnpm|yarn)\s+(i|install|add)\s+[^\n]*(-g\b|--global\b)"),
     "installs a program globally"),
    (re.compile(r"\bpip3?\s+install\b[^\n]*(--user|--system|-g\b)"), "installs into the system"),
    (re.compile(r"\b(apt|apt-get|brew|choco|winget|scoop|dnf|yum|pacman|snap)\s+"
                r"(install|remove|uninstall|upgrade|purge)\b", re.IGNORECASE),
     "changes system packages"),
    (re.compile(r"\bdocker\s+(rm|rmi|system\s+prune|volume\s+rm|image\s+prune|container\s+prune)\b"),
     "removes containers or images"),
    (re.compile(r"\b(chmod|chown|icacls|takeown)\b[^\n]*(-R\b|/T\b)", re.IGNORECASE),
     "changes permissions recursively"),
    (re.compile(r"\b(mkfs|diskpart|shutdown|reboot|reg\s+delete)\b", re.IGNORECASE),
     "affects the whole machine"),
    (re.compile(r"\bformat\s+[a-z]:", re.IGNORECASE), "formats a drive"),
    # Downloads run as code
    (re.compile(r"\b(curl|wget)\b[^|\n]*\|\s*(sudo\s+)?(sh|bash|zsh|python3?|node|powershell|pwsh|iex)\b",
                re.IGNORECASE), "runs a download as a script"),
    (re.compile(r"\b(iwr|invoke-webrequest|irm|invoke-restmethod)\b[^|\n]*\|\s*iex\b", re.IGNORECASE),
     "runs a download as a script"),
]


def classify(command: str) -> tuple[Tier, str]:
    """Return ("danger", reason) for commands to ask about, otherwise ("auto", "")."""
    cmd = command.strip()
    for pattern, reason in DANGER_PATTERNS:
        if pattern.search(cmd):
            return "danger", reason
    return "auto", ""
