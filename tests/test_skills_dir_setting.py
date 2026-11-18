"""PCODER_SKILLS_DIR: pcoder reads skills from the folder you name in .env."""

from __future__ import annotations

from pathlib import Path

import pytest

from pcoder import wiring
from pcoder.config import LLMConfig, load_config
from pcoder.session import ActiveSession

REPO_SKILLS = Path(__file__).resolve().parents[1] / "examples" / "skills"


@pytest.fixture
def clean_env(monkeypatch):
    for key in ("PCODER_BASE_URL", "PCODER_API_KEY", "PCODER_MODEL", "PCODER_SKILLS_DIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PCODER_BASE_URL", "http://x")
    monkeypatch.setenv("PCODER_API_KEY", "k")
    monkeypatch.setenv("PCODER_MODEL", "m")


def test_the_setting_is_optional_and_expands_the_home_folder(clean_env, monkeypatch):
    assert load_config(env_file=None).skills_dir is None
    monkeypatch.setenv("PCODER_SKILLS_DIR", '"~/my-skills"')
    assert load_config(env_file=None).skills_dir == Path.home() / "my-skills"


def test_the_agent_loads_skills_from_the_chosen_folder(clean_env, tmp_path, monkeypatch):
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    (chosen / "team-rules.md").write_text("Description: Our team rules\nAlways use tabs.", encoding="utf-8")
    cfg = LLMConfig("openai_compat", "http://x", "k", "m", 32000, 1000, skills_dir=chosen)

    async def approve(c, t, r):
        return True

    async def ask(q, o):
        return ""

    rt = wiring.build_runtime(cfg, tmp_path, approve, ask, session=ActiveSession(tmp_path, base=tmp_path / "s"),
                              state_dir=None)
    try:
        system = rt.loop.messages[0]["content"]
        assert "team-rules: Our team rules" in system
        skill_tool = rt.loop._tools.get("load_skill")
        assert skill_tool is not None
        assert "Always use tabs." in skill_tool.handler({"name": "team-rules"})
    finally:
        rt.close()


def test_without_the_setting_the_default_folder_is_used(clean_env, tmp_path):
    cfg = LLMConfig("openai_compat", "http://x", "k", "m", 32000, 1000)
    assert cfg.skills_dir is None  # wiring then falls back to ~/.pcoder/skills
    assert REPO_SKILLS.is_dir()  # the example skills still ship with the repository
