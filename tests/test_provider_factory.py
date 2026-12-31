import pytest

from bio_toolkit.gemini_adapter import GeminiAdapter
from bio_toolkit.ollama_adapter import OllamaAdapter
from bio_toolkit.provider_factory import create_provider


def test_create_provider_uses_configured_provider() -> None:
    provider = create_provider()

    assert isinstance(provider, GeminiAdapter)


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


def test_create_provider_selects_gemini(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import bio_toolkit.gemini_adapter as gemini_adapter
    import bio_toolkit.provider_factory as provider_factory

    expected_provider = object()
    monkeypatch.setattr(
        gemini_adapter,
        "create_gemini_adapter",
        lambda: expected_provider,
    )
    monkeypatch.setattr(
        provider_factory,
        "settings",
        SimpleNamespace(ai_provider="ollama"),
    )

    provider = provider_factory.create_provider("gemini")

    assert provider is expected_provider


def test_create_provider_uses_configured_gemini_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import bio_toolkit.gemini_adapter as gemini_adapter
    import bio_toolkit.provider_factory as provider_factory

    expected_provider = object()
    monkeypatch.setattr(
        gemini_adapter,
        "create_gemini_adapter",
        lambda: expected_provider,
    )
    monkeypatch.setattr(
        provider_factory,
        "settings",
        SimpleNamespace(ai_provider="gemini"),
    )

    assert provider_factory.create_provider() is expected_provider


def test_check_provider_readiness_uses_gemini_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    import bio_toolkit.provider_factory as provider_factory

    readiness_result = object()
    readiness_checker = Mock(return_value=readiness_result)
    provider = SimpleNamespace(check_readiness=readiness_checker)

    monkeypatch.setattr(
        provider_factory,
        "settings",
        SimpleNamespace(
            ai_provider="gemini",
            gemini_model="gemini-test-model",
            gemini_timeout=75,
        ),
    )
    monkeypatch.setattr(
        provider_factory,
        "create_provider",
        lambda: provider,
    )

    result = provider_factory.check_provider_readiness()

    assert result is readiness_result
    readiness_checker.assert_called_once_with(
        model_name="gemini-test-model",
        timeout=75,
    )


def test_check_provider_readiness_forwards_gemini_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    import bio_toolkit.provider_factory as provider_factory

    readiness_checker = Mock(return_value="ready")
    provider = SimpleNamespace(check_readiness=readiness_checker)

    monkeypatch.setattr(
        provider_factory,
        "settings",
        SimpleNamespace(
            ai_provider="gemini",
            gemini_model="gemini-default",
            gemini_timeout=75,
        ),
    )
    monkeypatch.setattr(
        provider_factory,
        "create_provider",
        lambda: provider,
    )

    result = provider_factory.check_provider_readiness(
        model_name="gemini-override",
        timeout=25,
    )

    assert result == "ready"
    readiness_checker.assert_called_once_with(
        model_name="gemini-override",
        timeout=25,
    )


def test_check_provider_readiness_preserves_ollama_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    import bio_toolkit.provider_factory as provider_factory

    readiness_checker = Mock(return_value="ready")
    provider = SimpleNamespace(check_readiness=readiness_checker)

    monkeypatch.setattr(
        provider_factory,
        "settings",
        SimpleNamespace(
            ai_provider="ollama",
            ollama_model="qwen2.5:3b",
            ollama_timeout=120,
        ),
    )
    monkeypatch.setattr(
        provider_factory,
        "create_provider",
        lambda: provider,
    )

    result = provider_factory.check_provider_readiness()

    assert result == "ready"
    readiness_checker.assert_called_once_with(
        model_name="qwen2.5:3b",
        timeout=120,
    )


def test_check_provider_readiness_rejects_unsupported_checker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import bio_toolkit.provider_factory as provider_factory

    monkeypatch.setattr(
        provider_factory,
        "settings",
        SimpleNamespace(
            ai_provider="gemini",
            gemini_model="gemini-test-model",
            gemini_timeout=75,
        ),
    )
    monkeypatch.setattr(
        provider_factory,
        "create_provider",
        lambda: object(),
    )

    with pytest.raises(NotImplementedError, match="does not support readiness"):
        provider_factory.check_provider_readiness()
