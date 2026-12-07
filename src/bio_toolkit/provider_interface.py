from dataclasses import dataclass
from typing import Any, Protocol


class AIProviderError(Exception):
    """Raised when an AI provider request fails."""


@dataclass(frozen=True)
class GenerationRequest:
    """Standardized request shared by all AI provider adapters."""

    prompt: str
    model_name: str
    timeout: int = 120

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty string.")

        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        if (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, int)
            or self.timeout <= 0
        ):
            raise ValueError("timeout must be a positive integer.")


@dataclass(frozen=True)
class GenerationResponse:
    """Provider-independent representation of a generated response."""

    provider: str
    model_name: str
    content: str
    raw_response: dict[str, Any]
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError("provider must be a non-empty string.")

        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("content must be a non-empty string.")

        if not isinstance(self.raw_response, dict):
            raise ValueError("raw_response must be a dictionary.")


class AIProvider(Protocol):
    """Contract that all AI provider adapters must implement."""

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Generate a response using the configured AI provider."""
        ...
