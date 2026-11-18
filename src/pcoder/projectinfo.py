"""What the project is: detected languages and tooling, project notes, and .pcoder.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# (label, marker files or globs in the project root)
STACK_MARKERS: list[tuple[str, tuple[str, ...]]] = [
    ("Python", ("pyproject.toml", "setup.py", "setup.cfg", "requirements.txt", "Pipfile")),
    ("JavaScript/TypeScript (Node)", ("package.json",)),
    ("TypeScript config", ("tsconfig.json",)),
    ("Deno", ("deno.json", "deno.jsonc")),
    ("Go", ("go.mod",)),
    ("Rust", ("Cargo.toml",)),
    ("Java (Maven)", ("pom.xml",)),
    ("Java/Kotlin (Gradle)", ("build.gradle", "build.gradle.kts", "settings.gradle",
                              "settings.gradle.kts")),
    (".NET", ("*.sln", "*.csproj", "*.fsproj")),
    ("Ruby", ("Gemfile",)),
    ("PHP", ("composer.json",)),
    ("Elixir", ("mix.exs",)),
    ("Dart/Flutter", ("pubspec.yaml",)),
    ("C/C++ (CMake)", ("CMakeLists.txt",)),
    ("Make", ("Makefile",)),
    ("Docker", ("Dockerfile", "docker-compose.yml", "compose.yaml")),
]
NOTES_FILES = ("AGENTS.md", "CLAUDE.md", "PCODER.md")
NOTES_CAP = 6000
CONFIG_NAME = ".pcoder.json"


def detect_stacks(root: Path) -> list[str]:
    found = []
    for label, markers in STACK_MARKERS:
        if any(any(root.glob(m)) if "*" in m else (root / m).exists() for m in markers):
            found.append(label)
    return found


def load_notes(root: Path) -> tuple[str, str] | None:
    """Return (file name, text) of the first project notes file, capped in length."""
    for name in NOTES_FILES:
        path = root / name
        if path.is_file():
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            return name, text[:NOTES_CAP]
    return None


def load_all_notes(root: Path) -> list[tuple[str, str]]:
    """Every notes file that exists (the repository's own plus pcoder's PCODER.md), capped."""
    found = []
    budget = NOTES_CAP
    for name in NOTES_FILES:
        path = root / name
        if not path.is_file() or budget <= 0:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")[:budget]
        except OSError:
            continue
        budget -= len(text)
        found.append((name, text))
    return found


def load_project_config(root: Path) -> dict[str, Any]:
    """Read .pcoder.json. Supported keys: "test_command", "verify_command" (strings).

    Commands from this file are only ever run if they are in the auto-approved set, so a
    cloned repository cannot make pcoder run an arbitrary command through it.
    """
    path = root / CONFIG_NAME
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}
