"""The example skills shipped in examples/skills/: they load, and every tool they mention exists."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from pcoder import wiring
from pcoder.config import LLMConfig
from pcoder.session import ActiveSession
from pcoder.skills import MAX_LISTED, MAX_SKILL_CHARS, list_skills, read_skill

FOLDER = Path(__file__).resolve().parents[1] / "examples" / "skills"
EXPECTED = {"windows-pitfalls", "root-cause-debugging", "self-review", "safe-refactor",
            "write-good-tests", "understand-a-codebase"}
# Registered only when a language server is installed, so a test machine may not have them.
OPTIONAL_TOOLS = {"lsp", "rename_symbol"}


@pytest.fixture(scope="module")
def tool_names(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("proj")
    cfg = LLMConfig("openai_compat", "http://localhost:1", "key", "m", 32000, 1000)

    async def approve(c, t, r):
        return True

    async def ask(q, o):
        return ""

    rt = wiring.build_runtime(cfg, tmp, approve, ask, session=ActiveSession(tmp, base=tmp / "s"),
                              state_dir=tmp / "state")
    try:
        return set(rt.loop._tools) | OPTIONAL_TOOLS
    finally:
        rt.close()


def test_all_example_skills_load_with_a_description():
    found = list_skills(FOLDER)
    assert EXPECTED <= set(found)
    assert len(found) <= MAX_LISTED
    for name in EXPECTED:
        assert found[name] and not found[name].lower().startswith("description")
        assert len(found[name]) < 160  # it is shown in every conversation, so keep it short
        text = read_skill(name, FOLDER)
        assert text is not None and len(text) < MAX_SKILL_CHARS


def test_every_tool_a_skill_mentions_really_exists(tool_names):
    mentioned = set()
    for path in FOLDER.glob("*.md"):
        for word in re.findall(r"`([a-z]+(?:_[a-z]+)+)`", path.read_text(encoding="utf-8")):
            mentioned.add((path.stem, word))
    unknown = {(skill, word) for skill, word in mentioned if word not in tool_names}
    assert not unknown, f"skills mention tools pcoder does not have: {sorted(unknown)}"
    assert len(mentioned) > 20  # the check really looked at something


def test_the_setup_script_would_copy_all_of_them():
    assert {p.stem for p in FOLDER.glob("*.md")} == EXPECTED
