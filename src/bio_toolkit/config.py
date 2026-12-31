import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

DEFAULT_AI_PROVIDER = "gemini"
SUPPORTED_AI_PROVIDERS = {"ollama", "gemini"}

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:1.5b"
DEFAULT_OLLAMA_TIMEOUT = 120
DEFAULT_OLLAMA_MAX_RESPONSE_BYTES = 10 * 1024 * 1024

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_TIMEOUT = 120

DEFAULT_MAFFT_TIMEOUT = 120
DEFAULT_MAFFT_MAX_OUTPUT_BYTES = 10 * 1024 * 1024

VALID_ENVIRONMENTS = {"development", "testing", "production"}
VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


@dataclass(frozen=True)
class Settings:
    environment: str
    ollama_base_url: str
    ollama_model: str
    ollama_timeout: int
    log_level: str
    ollama_max_response_bytes: int = DEFAULT_OLLAMA_MAX_RESPONSE_BYTES
    ai_provider: str = DEFAULT_AI_PROVIDER
    mafft_root: Path | None = None
    mafft_timeout: int = DEFAULT_MAFFT_TIMEOUT
    mafft_max_output_bytes: int = DEFAULT_MAFFT_MAX_OUTPUT_BYTES
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_timeout: int = DEFAULT_GEMINI_TIMEOUT
    gemini_api_key: str | None = None


def load_settings(
    environ: Mapping[str, str] | None = None,
    env_file: str | Path | None = None,
) -> Settings:
    if environ is None:
        load_dotenv(dotenv_path=env_file, override=False)
        environ = os.environ

    environment = environ.get("APP_ENV", "development").strip().lower()

    if environment not in VALID_ENVIRONMENTS:
        raise ValueError("APP_ENV must be development, testing, or production.")

    ai_provider = environ.get("AI_PROVIDER", DEFAULT_AI_PROVIDER).strip().lower()

    if ai_provider not in SUPPORTED_AI_PROVIDERS:
        supported = ", ".join(sorted(SUPPORTED_AI_PROVIDERS))
        raise ValueError(f"AI_PROVIDER must be one of: {supported}.")

    gemini_api_key = environ.get("GEMINI_API_KEY")
    if gemini_api_key is not None:
        gemini_api_key = gemini_api_key.strip()
        if not gemini_api_key:
            raise ValueError("GEMINI_API_KEY cannot be empty.")

    gemini_model = environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    if not gemini_model:
        raise ValueError("GEMINI_MODEL cannot be empty.")

    gemini_timeout_value = environ.get(
        "GEMINI_TIMEOUT", str(DEFAULT_GEMINI_TIMEOUT)
    ).strip()
    try:
        gemini_timeout = int(gemini_timeout_value)
    except ValueError as exc:
        raise ValueError("GEMINI_TIMEOUT must be a positive integer.") from exc
    if gemini_timeout <= 0:
        raise ValueError("GEMINI_TIMEOUT must be a positive integer.")

    base_url = environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL).strip()
    model = environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip()
    timeout_value = environ.get("OLLAMA_TIMEOUT", str(DEFAULT_OLLAMA_TIMEOUT)).strip()
    max_response_value = environ.get(
        "OLLAMA_MAX_RESPONSE_BYTES",
        str(DEFAULT_OLLAMA_MAX_RESPONSE_BYTES),
    ).strip()

    if not base_url:
        raise ValueError("OLLAMA_BASE_URL cannot be empty.")

    parsed_url = urlparse(base_url)

    if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
        raise ValueError("OLLAMA_BASE_URL must be a valid HTTP or HTTPS URL.")

    if not model:
        raise ValueError("OLLAMA_MODEL cannot be empty.")

    try:
        timeout = int(timeout_value)
    except ValueError as exc:
        raise ValueError("OLLAMA_TIMEOUT must be a positive integer.") from exc

    if timeout <= 0:
        raise ValueError("OLLAMA_TIMEOUT must be a positive integer.")

    try:
        max_response_bytes = int(max_response_value)
    except ValueError as exc:
        raise ValueError(
            "OLLAMA_MAX_RESPONSE_BYTES must be a positive integer."
        ) from exc

    if max_response_bytes <= 0:
        raise ValueError("OLLAMA_MAX_RESPONSE_BYTES must be a positive integer.")

    log_level = environ.get("LOG_LEVEL", "INFO").strip().upper()

    if log_level not in VALID_LOG_LEVELS:
        raise ValueError("LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR, or CRITICAL.")

    if environment == "production":
        if ai_provider == "ollama" and "OLLAMA_BASE_URL" not in environ:
            raise ValueError(
                "OLLAMA_BASE_URL must be explicitly configured in production."
            )
        if ai_provider == "gemini" and not gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY must be configured for Gemini in production."
            )
    mafft_root_value = environ.get("MAFFT_ROOT", "").strip()
    mafft_timeout_value = environ.get(
        "MAFFT_TIMEOUT",
        str(DEFAULT_MAFFT_TIMEOUT),
    ).strip()
    mafft_max_output_value = environ.get(
        "MAFFT_MAX_OUTPUT_BYTES",
        str(DEFAULT_MAFFT_MAX_OUTPUT_BYTES),
    ).strip()

    if not mafft_root_value and "MAFFT_ROOT" in environ:
        raise ValueError("MAFFT_ROOT cannot be empty when explicitly configured.")

    try:
        mafft_timeout = int(mafft_timeout_value)
    except ValueError as exc:
        raise ValueError("MAFFT_TIMEOUT must be a positive integer.") from exc

    if mafft_timeout <= 0:
        raise ValueError("MAFFT_TIMEOUT must be a positive integer.")

    try:
        mafft_max_output_bytes = int(mafft_max_output_value)
    except ValueError as exc:
        raise ValueError("MAFFT_MAX_OUTPUT_BYTES must be a positive integer.") from exc

    if mafft_max_output_bytes <= 0:
        raise ValueError("MAFFT_MAX_OUTPUT_BYTES must be a positive integer.")

    return Settings(
        environment=environment,
        ollama_base_url=base_url.rstrip("/"),
        ollama_model=model,
        ollama_timeout=timeout,
        log_level=log_level,
        ollama_max_response_bytes=max_response_bytes,
        ai_provider=ai_provider,
        mafft_root=Path(mafft_root_value) if mafft_root_value else None,
        mafft_timeout=mafft_timeout,
        mafft_max_output_bytes=mafft_max_output_bytes,
        gemini_model=gemini_model,
        gemini_timeout=gemini_timeout,
        gemini_api_key=gemini_api_key,
    )


settings = load_settings()
