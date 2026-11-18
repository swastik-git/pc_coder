"""Environment-driven configuration (PCODER_* variables)."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_CONTEXT_LIMIT = 32_000
DEFAULT_MAX_OUTPUT_TOKENS = 8_192
DEFAULT_SESSION_TOKEN_BUDGET = 4_000_000  # blueprint §10.6: hard stop per session
DEFAULT_DAILY_TOKEN_BUDGET = 8_000_000  # blueprint §10.6: hard stop per day, across sessions


class ConfigError(ValueError):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    base_url: str
    api_key: str
    model: str
    context_limit: int
    max_output_tokens: int
    session_token_budget: int = DEFAULT_SESSION_TOKEN_BUDGET
    daily_token_budget: int = DEFAULT_DAILY_TOKEN_BUDGET
    summary_model: str | None = None  # optional cheaper model for conversation summaries
    vision_model: str = "anthropic/claude-haiku-5.5"  # used by analyze_image only
    embed_backend: str = "http"  # "http" (provider endpoint), "local" (fastembed) or "off"
    embed_model: str | None = None  # default depends on the backend
    show_shell_logs: bool = True  # show command output blocks in the full-screen app
    skills_dir: Path | None = None  # PCODER_SKILLS_DIR: where your skill .md files are read from


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc
    if value <= 0:
        raise ConfigError(f"{name} must be positive, got {value}")
    return value


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{name} must be true or false, got {raw!r}")


def _path_env(name: str) -> Path | None:
    raw = os.environ.get(name, "").strip().strip('"')
    return Path(raw).expanduser() if raw else None


def default_env_files(project_root: Path) -> list[str]:
    """Where to look for settings, first match wins: the project, the current folder,
    ~/.pcoder/.env, then the folder pcoder itself was installed from."""
    install_root = Path(__file__).resolve().parents[2]
    candidates = [
        project_root / ".env",
        Path.cwd() / ".env",
        Path.home() / ".pcoder" / ".env",
        install_root / ".env",
    ]
    seen: list[str] = []
    keys: set[str] = set()
    for path in candidates:
        key = os.path.normcase(os.path.abspath(path))
        if path.is_file() and key not in keys:
            keys.add(key)
            seen.append(str(path))
    return seen


def load_config(env_file: str | Sequence[str] | None = ".env") -> LLMConfig:
    """Read configuration from the environment, optionally seeded from .env files.

    Real environment variables take precedence over .env values, and earlier files take
    precedence over later ones.
    """
    if env_file:
        files = [env_file] if isinstance(env_file, str) else list(env_file)
        for path in files:
            load_dotenv(path, override=False)

    provider = os.environ.get("PCODER_PROVIDER", "openai_compat")
    if provider != "openai_compat":
        raise ConfigError(f"Unsupported PCODER_PROVIDER: {provider!r}")

    base_url = os.environ.get("PCODER_BASE_URL", "").strip()
    api_key = os.environ.get("PCODER_API_KEY", "").strip()
    model = os.environ.get("PCODER_MODEL", "").strip()
    if not base_url:
        raise ConfigError("PCODER_BASE_URL is required")
    if not api_key:
        raise ConfigError("PCODER_API_KEY is required")
    if not model:
        raise ConfigError("PCODER_MODEL is required")

    return LLMConfig(
        provider=provider,
        base_url=base_url.rstrip("/"),
        api_key=api_key,
        model=model,
        context_limit=_int_env("PCODER_CONTEXT_LIMIT", DEFAULT_CONTEXT_LIMIT),
        max_output_tokens=_int_env("PCODER_MAX_OUTPUT_TOKENS", DEFAULT_MAX_OUTPUT_TOKENS),
        session_token_budget=_int_env("PCODER_SESSION_TOKEN_BUDGET", DEFAULT_SESSION_TOKEN_BUDGET),
        daily_token_budget=_int_env("PCODER_DAILY_TOKEN_BUDGET", DEFAULT_DAILY_TOKEN_BUDGET),
        summary_model=os.environ.get("PCODER_SUMMARY_MODEL", "").strip() or None,
        vision_model=os.environ.get("PCODER_VISION_MODEL", "").strip() or "anthropic/claude-haiku-5.5",
        embed_backend=os.environ.get("PCODER_EMBEDDINGS", "http").strip().lower() or "http",
        embed_model=os.environ.get("PCODER_EMBED_MODEL", "").strip() or None,
        show_shell_logs=_bool_env("PCODER_SHOW_SHELL_LOGS", True),
        skills_dir=_path_env("PCODER_SKILLS_DIR"),
    )
