"""Canonical provider identity compatibility helpers."""

from typing import Any

LEGACY_PROVIDER_IDENTITIES = {
    "GeminiAdapter": "gemini",
    "OllamaAdapter": "ollama",
}


def normalize_provider_identity(value: Any) -> Any:
    """Normalize known historical adapter class names."""
    if not isinstance(value, str):
        return value

    return LEGACY_PROVIDER_IDENTITIES.get(value, value)
