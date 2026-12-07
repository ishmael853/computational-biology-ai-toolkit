import pytest

from bio_toolkit.ollama_adapter import OllamaAdapter
from bio_toolkit.provider_factory import create_provider


def test_create_provider_uses_configured_provider() -> None:
    provider = create_provider()

    assert isinstance(provider, OllamaAdapter)


def test_create_provider_accepts_ollama_name() -> None:
    provider = create_provider("ollama")

    assert isinstance(provider, OllamaAdapter)


def test_create_provider_normalizes_provider_name() -> None:
    provider = create_provider("  OLLAMA  ")

    assert isinstance(provider, OllamaAdapter)


@pytest.mark.parametrize(
    "provider_name",
    [
        "",
        "   ",
    ],
)
def test_create_provider_rejects_empty_provider_name(
    provider_name: str,
) -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        create_provider(provider_name)


def test_create_provider_rejects_unsupported_provider() -> None:
    with pytest.raises(ValueError, match="Unsupported AI provider"):
        create_provider("unsupported-provider")


def test_create_provider_rejects_non_string_provider_name() -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        create_provider(123)  # type: ignore[arg-type]
