"""scripts/setup.py: the parts that change files (run against a temporary home folder)."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "setup.py"


@pytest.fixture
def setup_module():
    spec = importlib.util.spec_from_file_location("pcoder_setup_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def make(module, **kw):
    args = argparse.Namespace(yes=True, dry_run=False, skip_start=True, **kw)
    return module.Setup(args)


def test_set_value_replaces_active_lines_and_appends_missing_ones(setup_module):
    text = "PCODER_MODEL=\n# PCODER_EMBEDDINGS=http\nPCODER_API_KEY=sk-or-...\n"
    text = setup_module.set_value(text, "PCODER_MODEL", "z-ai/glm-5.3-flash")
    text = setup_module.set_value(text, "PCODER_EMBEDDINGS", "local")
    text = setup_module.set_value(text, "PCODER_API_KEY", r"sk-or-v1-a\1b$2")  # backslashes stay literal
    assert "PCODER_MODEL=z-ai/glm-5.3-flash" in text
    assert "# PCODER_EMBEDDINGS=http" in text  # the commented example line is left alone
    assert text.endswith("\nPCODER_EMBEDDINGS=local\n")  # and the real setting is added at the end
    assert "PCODER_API_KEY=sk-or-v1-a\\1b$2" in text


def test_example_skills_are_copied_without_overwriting_yours(setup_module, tmp_path, monkeypatch):
    monkeypatch.setattr(setup_module.Path, "home", lambda: tmp_path)
    target = tmp_path / ".pcoder" / "skills"
    make(setup_module).install_skills()
    copied = target / "windows-pitfalls.md"
    assert copied.is_file() and "260 characters" in copied.read_text(encoding="utf-8")
    copied.write_text("my own edited version", encoding="utf-8")
    make(setup_module).install_skills()  # running setup again keeps the user's edits
    assert copied.read_text(encoding="utf-8") == "my own edited version"


def test_dry_run_copies_nothing(setup_module, tmp_path, monkeypatch):
    monkeypatch.setattr(setup_module.Path, "home", lambda: tmp_path)
    runner = make(setup_module)
    runner.args.dry_run = True
    runner.install_skills()
    assert not (tmp_path / ".pcoder").exists()
