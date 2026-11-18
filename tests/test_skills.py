import pytest

from pcoder.prompt import build_system_prompt
from pcoder.skills import MAX_SKILL_CHARS, list_skills, read_skill
from pcoder.tools.registry import READ_ONLY_TOOLS, build_tools
from pcoder.tools.workspace import Workspace


@pytest.fixture
def skills(tmp_path):
    folder = tmp_path / "skills"
    folder.mkdir()
    (folder / "go-testing.md").write_text("# Table-driven Go tests\n\nUse t.Run for each case.\n", encoding="utf-8")
    (folder / "release.md").write_text("description: How I cut a release\n\n1. tag\n2. push\n", encoding="utf-8")
    (folder / "bad name!.md").write_text("ignored", encoding="utf-8")
    (folder / "notes.txt").write_text("not markdown", encoding="utf-8")
    return folder


def test_skills_are_listed_with_their_first_line_as_description(skills):
    assert list_skills(skills) == {"go-testing": "Table-driven Go tests", "release": "How I cut a release"}
    assert list_skills(skills / "missing") == {}


def test_reading_a_skill_and_refusing_bad_names(skills):
    assert "t.Run" in read_skill("go-testing", skills)
    assert read_skill("nope", skills) is None
    for bad in ("../secret", "..\\secret", "a/b", "", "go-testing.md", "bad name!"):
        assert read_skill(bad, skills) is None, bad


def test_long_skills_are_capped(tmp_path):
    (tmp_path / "big.md").write_text("x" * (MAX_SKILL_CHARS + 5000), encoding="utf-8")
    assert len(read_skill("big", tmp_path)) == MAX_SKILL_CHARS


def test_the_tool_exists_only_when_there_are_skills(skills, tmp_path):
    with_skills = {t.name for t in build_tools(Workspace(tmp_path), lambda c, t, r: None, skills_dir=skills)}
    assert "load_skill" in with_skills
    empty = tmp_path / "none"
    empty.mkdir()
    assert "load_skill" not in {t.name for t in build_tools(Workspace(tmp_path), lambda c, t, r: None, skills_dir=empty)}
    assert "load_skill" not in {t.name for t in build_tools(Workspace(tmp_path), lambda c, t, r: None)}


def test_load_skill_returns_text_or_lists_what_exists(skills, tmp_path):
    tool = next(t for t in build_tools(Workspace(tmp_path), lambda c, t, r: None, skills_dir=skills)
                if t.name == "load_skill")
    assert "Use t.Run" in tool.handler({"name": "go-testing"})
    missing = tool.handler({"name": "../etc/passwd"})
    assert "no skill named" in missing and "go-testing" in missing and "release" in missing
    assert not tool.untrusted and tool.read_only and "load_skill" in READ_ONLY_TOOLS


def test_the_system_prompt_lists_skills_only_when_present(skills, tmp_path):
    prompt = build_system_prompt(tmp_path, list_skills(skills))
    assert "go-testing: Table-driven Go tests" in prompt and "load_skill" in prompt
    assert "skills" not in build_system_prompt(tmp_path, {}).split("Platform:")[1]


def test_the_example_skill_shipped_in_the_repository_is_valid():
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "examples" / "skills"
    found = list_skills(folder)
    assert "windows-pitfalls" in found
    assert found["windows-pitfalls"].startswith("Windows pitfalls")  # the Description: prefix is dropped
    text = read_skill("windows-pitfalls", folder)
    assert text is not None and len(text) < MAX_SKILL_CHARS and "260 characters" in text
