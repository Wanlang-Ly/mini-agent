import os

import pytest

from miniagent.config import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    Config,
    ConfigError,
    load_env,
)

ENV_NAMES = ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL")


def clear_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def test_from_env_uses_defaults(monkeypatch):
    clear_env(monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")

    config = Config.from_env()

    assert config.api_key == "test-key"
    assert config.base_url == "https://api.deepseek.com"
    assert config.model == "deepseek-chat"
    assert config.base_url == DEFAULT_BASE_URL
    assert config.model == DEFAULT_MODEL


def test_from_env_reads_custom_values(monkeypatch):
    clear_env(monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "  test-key  ")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", " https://example.com/v1 ")
    monkeypatch.setenv("DEEPSEEK_MODEL", " deepseek-reasoner ")

    config = Config.from_env()

    assert config.api_key == "test-key"
    assert config.base_url == "https://example.com/v1"
    assert config.model == "deepseek-reasoner"


@pytest.mark.parametrize("key", [None, "", "   "])
def test_missing_api_key_raises_config_error(monkeypatch, key):
    clear_env(monkeypatch)
    if key is not None:
        monkeypatch.setenv("DEEPSEEK_API_KEY", key)

    with pytest.raises(ConfigError) as exc_info:
        Config.from_env()

    assert "DEEPSEEK_API_KEY" in str(exc_info.value)


def test_blank_base_url_and_model_fall_back_to_defaults(monkeypatch):
    clear_env(monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "   ")
    monkeypatch.setenv("DEEPSEEK_MODEL", "")

    config = Config.from_env()

    assert config.base_url == DEFAULT_BASE_URL
    assert config.model == DEFAULT_MODEL


def test_load_env_reads_file_and_keeps_existing_env(monkeypatch, tmp_path):
    clear_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DEEPSEEK_API_KEY=from-file\nDEEPSEEK_MODEL=file-model\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DEEPSEEK_MODEL", "from-system")

    load_env(env_file)

    assert os.getenv("DEEPSEEK_API_KEY") == "from-file"
    assert os.getenv("DEEPSEEK_MODEL") == "from-system"
