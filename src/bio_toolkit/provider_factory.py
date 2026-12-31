from bio_toolkit.config import settings
from bio_toolkit.ollama_adapter import OllamaAdapter
from bio_toolkit.provider_interface import AIProvider, ProviderReadiness


def create_provider(provider_name: str | None = None) -> AIProvider:
    """Create an AI provider adapter using the configured provider."""

    selected_provider = (
        provider_name if provider_name is not None else settings.ai_provider
    )

    if not isinstance(selected_provider, str) or not selected_provider.strip():
        raise ValueError("provider_name must be a non-empty string.")

    selected_provider = selected_provider.strip().lower()

    if selected_provider == "ollama":
        return OllamaAdapter(
            base_url=settings.ollama_base_url,
            max_response_bytes=settings.ollama_max_response_bytes,
        )

    if selected_provider == "gemini":
        from bio_toolkit.gemini_adapter import create_gemini_adapter

        return create_gemini_adapter()

    raise ValueError(f"Unsupported AI provider: {selected_provider}")


def check_provider_readiness(
    model_name: str | None = None,
    timeout: int | None = None,
) -> ProviderReadiness:
    """Check readiness of the configured AI provider without generating output."""

    provider_name = settings.ai_provider

    if provider_name == "gemini":
        selected_model = model_name if model_name is not None else settings.gemini_model
        selected_timeout = timeout if timeout is not None else settings.gemini_timeout
    else:
        selected_model = model_name if model_name is not None else settings.ollama_model
        selected_timeout = timeout if timeout is not None else settings.ollama_timeout

    provider = create_provider()

    readiness_checker = getattr(provider, "check_readiness", None)
    if not callable(readiness_checker):
        raise NotImplementedError(
            f"Provider '{provider_name}' does not support readiness checks."
        )

    return readiness_checker(
        model_name=selected_model,
        timeout=selected_timeout,
    )
