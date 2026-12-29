import math
from dataclasses import dataclass
from typing import Any, Literal, Protocol

ReadinessStatus = Literal["ready", "degraded", "unavailable"]


class AIProviderError(Exception):
    """Raised when an AI provider request fails."""


@dataclass(frozen=True)
class GenerationRequest:
    """Standardized request shared by all AI provider adapters."""

    prompt: str
    model_name: str
    timeout: int = 120
    temperature: float | None = None
    seed: int | None = None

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

        if self.temperature is not None and (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or self.temperature < 0
        ):
            raise ValueError(
                "temperature must be a finite non-negative number or None."
            )

        if self.seed is not None and (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError("seed must be a non-negative integer or None.")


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


@dataclass(frozen=True)
class ProviderReadiness:
    """Provider-independent result of a service and model readiness check."""

    provider: str
    model_name: str
    status: ReadinessStatus
    service_available: bool
    model_available: bool | None
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError("provider must be a non-empty string.")

        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        if self.status not in {"ready", "degraded", "unavailable"}:
            raise ValueError("status must be ready, degraded, or unavailable.")

        if not isinstance(self.service_available, bool):
            raise ValueError("service_available must be a boolean.")

        if self.model_available is not None and not isinstance(
            self.model_available, bool
        ):
            raise ValueError("model_available must be a boolean or None.")

        if not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("message must be a non-empty string.")

        if self.status == "ready" and not (
            self.service_available and self.model_available is True
        ):
            raise ValueError("ready status requires an available service and model.")

        if self.status == "degraded" and not (
            self.service_available and self.model_available is False
        ):
            raise ValueError(
                "degraded status requires an available service and missing model."
            )

        if self.status == "unavailable" and self.service_available:
            raise ValueError("unavailable status requires an unavailable service.")


class AIProvider(Protocol):
    """Contract that all AI provider adapters must implement."""

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Generate a response using the configured AI provider."""
        ...
