from typing import Any

from bio_toolkit.config import settings
from bio_toolkit.ollama_provider import (
    DEFAULT_MAX_RESPONSE_BYTES,
    DEFAULT_OLLAMA_URL,
    OllamaProviderError,
    generate_ollama_response,
)
from bio_toolkit.ollama_readiness import check_ollama_readiness
from bio_toolkit.provider_interface import (
    AIProviderError,
    GenerationRequest,
    GenerationResponse,
    ProviderReadiness,
)


class OllamaAdapter:
    """Adapts Ollama's native API to the common AI provider interface."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string.")

        if (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or max_response_bytes <= 0
        ):
            raise ValueError("max_response_bytes must be a positive integer.")

        self.base_url = base_url.rstrip("/")
        self.max_response_bytes = max_response_bytes

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Generate a standardized response using Ollama."""

        if not isinstance(request, GenerationRequest):
            raise TypeError("request must be a GenerationRequest instance.")

        try:
            raw_response = generate_ollama_response(
                prompt=request.prompt,
                model_name=request.model_name,
                base_url=self.base_url,
                timeout=request.timeout,
                max_response_bytes=self.max_response_bytes,
                temperature=request.temperature,
                seed=request.seed,
            )

        except OllamaProviderError as exc:
            raise AIProviderError(str(exc)) from exc

        message: Any = raw_response.get("message")

        if not isinstance(message, dict):
            raise AIProviderError("Ollama response is missing its message object.")

        content = message.get("content")

        if not isinstance(content, str) or not content.strip():
            raise AIProviderError("Ollama returned empty or invalid message content.")

        return GenerationResponse(
            provider="Ollama",
            model_name=str(raw_response.get("model", request.model_name)),
            content=content,
            raw_response=raw_response,
            usage={
                key: raw_response[key]
                for key in ("prompt_eval_count", "eval_count")
                if key in raw_response
            },
            finish_reason=(
                str(raw_response["done_reason"])
                if raw_response.get("done_reason") is not None
                else None
            ),
        )

    def check_readiness(
        self,
        model_name: str,
        timeout: int = 120,
    ) -> ProviderReadiness:
        """Check Ollama service and requested model availability."""

        return check_ollama_readiness(
            model_name=model_name,
            base_url=self.base_url,
            timeout=timeout,
        )


def create_ollama_adapter() -> OllamaAdapter:
    """Create an Ollama adapter using the application configuration."""

    return OllamaAdapter(
        base_url=settings.ollama_base_url,
        max_response_bytes=settings.ollama_max_response_bytes,
    )
