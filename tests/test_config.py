from pathlib import Path

import pytest

from bio_toolkit.config import (
    DEFAULT_MAFFT_MAX_OUTPUT_BYTES,
    DEFAULT_MAFFT_TIMEOUT,
    DEFAULT_OLLAMA_MAX_RESPONSE_BYTES,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_TIMEOUT,
    DEFAULT_OLLAMA_URL,
    Settings,
    load_settings,
)


def test_load_settings_uses_defaults():
    settings = load_settings(environ={})

    assert settings == Settings(
        environment="development",
        ollama_base_url=DEFAULT_OLLAMA_URL,
        ollama_model=DEFAULT_OLLAMA_MODEL,
        ollama_timeout=DEFAULT_OLLAMA_TIMEOUT,
        log_level="INFO",
    )
    assert settings.ollama_max_response_bytes == DEFAULT_OLLAMA_MAX_RESPONSE_BYTES


def test_load_settings_uses_custom_environment():
    settings = load_settings(
        environ={
            "APP_ENV": "testing",
            "OLLAMA_BASE_URL": "http://127.0.0.1:11434/",
            "OLLAMA_MODEL": "custom-model",
            "OLLAMA_TIMEOUT": "60",
            "OLLAMA_MAX_RESPONSE_BYTES": "2048",
        }
    )

    assert settings.environment == "testing"
    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.ollama_model == "custom-model"
    assert settings.ollama_timeout == 60
    assert settings.ollama_max_response_bytes == 2048


@pytest.mark.parametrize("environment", ["", "staging", "invalid"])
def test_load_settings_rejects_invalid_environment(environment):
    with pytest.raises(ValueError, match="APP_ENV"):
        load_settings(environ={"APP_ENV": environment})


@pytest.mark.parametrize(
    "url",
    [
        "",
        "localhost:11434",
        "ftp://localhost:11434",
        "http://",
    ],
)
def test_load_settings_rejects_invalid_ollama_url(url):
    with pytest.raises(ValueError, match="OLLAMA_BASE_URL"):
        load_settings(environ={"OLLAMA_BASE_URL": url})


def test_load_settings_rejects_empty_model():
    with pytest.raises(ValueError, match="OLLAMA_MODEL"):
        load_settings(environ={"OLLAMA_MODEL": "  "})


@pytest.mark.parametrize("timeout", ["invalid", "0", "-1", "1.5", ""])
def test_load_settings_rejects_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="OLLAMA_TIMEOUT"):
        load_settings(environ={"OLLAMA_TIMEOUT": timeout})


@pytest.mark.parametrize(
    "limit",
    ["invalid", "0", "-1", "1.5", ""],
)
def test_load_settings_rejects_invalid_max_response_bytes(limit):
    with pytest.raises(ValueError, match="OLLAMA_MAX_RESPONSE_BYTES"):
        load_settings(environ={"OLLAMA_MAX_RESPONSE_BYTES": limit})


def test_load_settings_requires_explicit_ollama_url_in_production():
    with pytest.raises(ValueError, match="explicitly configured"):
        load_settings(environ={"APP_ENV": "production", "AI_PROVIDER": "ollama"})


def test_load_settings_accepts_production_configuration():
    settings = load_settings(
        environ={
            "APP_ENV": "production",
            "AI_PROVIDER": "ollama",
            "OLLAMA_BASE_URL": "https://ollama.example.com",
        }
    )

    assert settings.environment == "production"
    assert settings.ollama_base_url == "https://ollama.example.com"


def test_load_settings_reads_env_file(tmp_path, monkeypatch):
    env_file = Path(tmp_path) / ".env"
    env_file.write_text(
        "APP_ENV=testing\n"
        "OLLAMA_MODEL=env-file-model\n"
        "OLLAMA_TIMEOUT=90\n"
        "OLLAMA_MAX_RESPONSE_BYTES=4096\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_TIMEOUT", raising=False)
    monkeypatch.delenv("OLLAMA_MAX_RESPONSE_BYTES", raising=False)

    settings = load_settings(env_file=env_file)

    assert settings.environment == "testing"
    assert settings.ollama_model == "env-file-model"
    assert settings.ollama_timeout == 90
    assert settings.ollama_max_response_bytes == 4096


def test_load_settings_environment_variables_override_env_file(tmp_path, monkeypatch):
    env_file = Path(tmp_path) / ".env"
    env_file.write_text(
        "APP_ENV=testing\nOLLAMA_MODEL=file-model\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("OLLAMA_MODEL", "system-model")

    settings = load_settings(env_file=env_file)

    assert settings.environment == "development"
    assert settings.ollama_model == "system-model"


def test_load_settings_uses_default_log_level():
    settings = load_settings(environ={})

    assert settings.log_level == "INFO"


def test_load_settings_accepts_custom_log_level():
    settings = load_settings(environ={"LOG_LEVEL": "DEBUG"})

    assert settings.log_level == "DEBUG"


@pytest.mark.parametrize(
    "log_level",
    ["", "INVALID", "TRACE", "verbose"],
)
def test_load_settings_rejects_invalid_log_level(log_level):
    with pytest.raises(ValueError, match="LOG_LEVEL"):
        load_settings(environ={"LOG_LEVEL": log_level})


def test_load_settings_uses_mafft_defaults():
    settings = load_settings(environ={})

    assert settings.mafft_root is None
    assert settings.mafft_timeout == DEFAULT_MAFFT_TIMEOUT
    assert settings.mafft_max_output_bytes == DEFAULT_MAFFT_MAX_OUTPUT_BYTES


def test_load_settings_accepts_mafft_configuration(tmp_path):
    settings = load_settings(
        environ={
            "MAFFT_ROOT": str(tmp_path),
            "MAFFT_TIMEOUT": "60",
            "MAFFT_MAX_OUTPUT_BYTES": "2048",
        }
    )

    assert settings.mafft_root == tmp_path
    assert settings.mafft_timeout == 60
    assert settings.mafft_max_output_bytes == 2048


@pytest.mark.parametrize("value", ["", "invalid", "0", "-1", "1.5"])
def test_load_settings_rejects_invalid_mafft_timeout(value):
    with pytest.raises(ValueError, match="MAFFT_TIMEOUT"):
        load_settings(environ={"MAFFT_TIMEOUT": value})


@pytest.mark.parametrize("value", ["invalid", "0", "-1", "1.5", ""])
def test_load_settings_rejects_invalid_mafft_output_limit(value):
    with pytest.raises(ValueError, match="MAFFT_MAX_OUTPUT_BYTES"):
        load_settings(environ={"MAFFT_MAX_OUTPUT_BYTES": value})


def test_load_settings_rejects_empty_mafft_root():
    with pytest.raises(ValueError, match="MAFFT_ROOT"):
        load_settings(environ={"MAFFT_ROOT": " "})
