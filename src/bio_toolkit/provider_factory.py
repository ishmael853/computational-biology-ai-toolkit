from bio_toolkit.config import settings
from bio_toolkit.ollama_adapter import OllamaAdapter
from bio_toolkit.provider_interface import AIProvider


def create_provider(provider_name: str | None = None) -> AIProvider:
    """Create an AI provider adapter using the configured provider."""

    selected_provider = (
        provider_name if provider_name is not None else settings.ai_provider
    )

    if not isinstance(selected_provider, str) or not selected_provider.strip():
        raise ValueError("provider_name must be a non-empty string.")

    selected_provider = selected_provider.strip().lower()

    if selected_provider == "ollama":
        return OllamaAdapter(base_url=settings.ollama_base_url)

    raise ValueError(f"Unsupported AI provider: {selected_provider}")
