import pytest

from pcoder.config import ConfigError, load_config
from pcoder.provider.catalog import get_model_info


def _clear(monkeypatch):
    for k in list(__import__("os").environ):
        if k.startswith("PCODER_"):
            monkeypatch.delenv(k, raising=False)


def test_loads_required_and_defaults(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("PCODER_BASE_URL", "https://example.com/v1/")
    monkeypatch.setenv("PCODER_API_KEY", "k")
    monkeypatch.setenv("PCODER_MODEL", "m")
    cfg = load_config(env_file=None)
    assert cfg.base_url == "https://example.com/v1"  # trailing slash stripped
    assert cfg.context_limit == 32_000
    assert cfg.max_output_tokens == 8_192


def test_missing_key_raises(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("PCODER_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("PCODER_MODEL", "m")
    with pytest.raises(ConfigError, match="PCODER_API_KEY"):
        load_config(env_file=None)


def test_non_positive_int_rejected(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("PCODER_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("PCODER_API_KEY", "k")
    monkeypatch.setenv("PCODER_MODEL", "m")
    monkeypatch.setenv("PCODER_CONTEXT_LIMIT", "0")
    with pytest.raises(ConfigError):
        load_config(env_file=None)


def test_catalog_has_glm_flash():
    info = get_model_info("glm-5.3-flash")
    assert info is not None
    assert info.context_length == 32_000
