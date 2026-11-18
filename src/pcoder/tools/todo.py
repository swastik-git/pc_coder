"""A simple task list the agent keeps for multi-step work. Persisted per project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

STATUSES = ("pending", "in_progress", "done")
MARK = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]"}


class TodoStore:
    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self.items: list[dict[str, str]] = []
        if path and path.is_file():
            try:
                self.items = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self.items = []

    def write(self, todos: list[dict[str, Any]]) -> str:
        cleaned: list[dict[str, str]] = []
        for i, todo in enumerate(todos, 1):
            text = str(todo.get("text", "")).strip()
            status = str(todo.get("status", "pending"))
            if not text:
                raise ValueError(f"todo {i} has no text")
            if status not in STATUSES:
                raise ValueError(f"todo {i} has invalid status {status!r}; use {STATUSES}")
            cleaned.append({"text": text, "status": status})
        self.items = cleaned
        self._save()
        return self.read()

    def read(self) -> str:
        if not self.items:
            return "(no todos)"
        return "\n".join(f"{MARK[t['status']]} {t['text']}" for t in self.items)

    def _save(self) -> None:
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(self.items, indent=1), encoding="utf-8")
