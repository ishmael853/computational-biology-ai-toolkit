from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from google.genai import errors, types

from bio_toolkit.gemini_adapter import GeminiAdapter, create_gemini_adapter
from bio_toolkit.provider_interface import (
    AIProviderError,
    GenerationRequest,
    GenerationResponse,
)


class FakeResponse:
    text = "DNA replication copies DNA."
    model_version = "gemini-test-version"
    candidates = [SimpleNamespace(finish_reason=types.FinishReason.STOP)]
    usage_metadata = SimpleNamespace(
        model_dump=lambda **kwargs: {
            "prompt_token_count": 12,
            "candidates_token_count": 20,
        }
    )

    @staticmethod
    def model_dump(**kwargs):
        return {"text": "DNA replication copies DNA."}


@pytest.fixture
def adapter() -> GeminiAdapter:
    return GeminiAdapter(api_key="test-key", timeout=45)


@pytest.fixture
def valid_request() -> GenerationRequest:
    return GenerationRequest(
        prompt="Explain DNA replication.",
        model_name="gemini-test-model",
        timeout=30,
    )


def test_client_creation_reports_missing_optional_sdk(
    adapter: GeminiAdapter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    original_import = builtins.__import__

    def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "google" and "genai" in fromlist:
            raise ImportError("Simulated missing Gemini SDK")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    with pytest.raises(AIProviderError, match="optional 'gemini' dependency"):
        adapter._create_client(timeout=30)


def test_generation_reports_missing_optional_sdk(
    adapter: GeminiAdapter,
    valid_request: GenerationRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    original_import = builtins.__import__

    def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "google.genai":
            raise ImportError("Simulated missing Gemini SDK")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    with pytest.raises(AIProviderError, match="optional 'gemini' dependency"):
        adapter.generate(valid_request)


def test_readiness_reports_missing_optional_sdk(
    adapter: GeminiAdapter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    original_import = builtins.__import__

    def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "google.genai":
            raise ImportError("Simulated missing Gemini SDK")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    result = adapter.check_readiness("gemini-test-model")

    assert result.status == "unavailable"
    assert result.service_available is False
    assert result.model_available is None
    assert "optional 'gemini' dependency" in result.message


def test_adapter_normalizes_gemini_response(
    adapter: GeminiAdapter,
    valid_request: GenerationRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=Mock(return_value=FakeResponse()))
    )
    monkeypatch.setattr(adapter, "_create_client", lambda timeout: fake_client)

    response = adapter.generate(valid_request)

    assert isinstance(response, GenerationResponse)
    assert adapter.provider_name == "gemini"
    assert response.provider == "Gemini"
    assert response.model_name == "gemini-test-version"
    assert response.content == "DNA replication copies DNA."
    assert response.raw_response == {"text": "DNA replication copies DNA."}
    assert response.usage == {
        "prompt_token_count": 12,
        "candidates_token_count": 20,
    }
    assert response.finish_reason == "STOP"
    fake_client.models.generate_content.assert_called_once_with(
        model="gemini-test-model",
        contents="Explain DNA replication.",
        config=None,
    )


def test_adapter_forwards_generation_settings(
    adapter: GeminiAdapter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = GenerationRequest(
        prompt="Calculate GC content.",
        model_name="gemini-test-model",
        temperature=0.0,
        seed=42,
    )
    fake_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=Mock(return_value=FakeResponse()))
    )
    monkeypatch.setattr(adapter, "_create_client", lambda timeout: fake_client)
    monkeypatch.setattr(
        types,
        "GenerateContentConfig",
        lambda **kwargs: kwargs,
    )

    adapter.generate(request)

    call = fake_client.models.generate_content.call_args
    assert call.kwargs["config"] == {"temperature": 0.0, "seed": 42}


def test_adapter_uses_request_timeout(
    adapter: GeminiAdapter,
    valid_request: GenerationRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    create_client = Mock(
        return_value=SimpleNamespace(
            models=SimpleNamespace(generate_content=Mock(return_value=FakeResponse()))
        )
    )
    monkeypatch.setattr(adapter, "_create_client", create_client)

    adapter.generate(valid_request)

    create_client.assert_called_once_with(30)


def test_adapter_rejects_empty_response_content(
    adapter: GeminiAdapter,
    valid_request: GenerationRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = SimpleNamespace(
        text=" ",
        model_version="gemini-test-model",
    )
    fake_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=Mock(return_value=response))
    )
    monkeypatch.setattr(adapter, "_create_client", lambda timeout: fake_client)

    with pytest.raises(AIProviderError, match="empty or invalid"):
        adapter.generate(valid_request)


def test_adapter_wraps_generation_errors(
    adapter: GeminiAdapter,
    valid_request: GenerationRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=Mock(side_effect=RuntimeError("simulated failure"))
        )
    )
    monkeypatch.setattr(adapter, "_create_client", lambda timeout: fake_client)

    with pytest.raises(AIProviderError, match="Gemini request failed"):
        adapter.generate(valid_request)


def test_adapter_preserves_api_error_status(
    adapter: GeminiAdapter,
    valid_request: GenerationRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_error = errors.APIError(429, {"message": "Rate limit exceeded"})
    fake_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=Mock(side_effect=api_error))
    )
    monkeypatch.setattr(adapter, "_create_client", lambda timeout: fake_client)

    with pytest.raises(AIProviderError, match="HTTP 429"):
        adapter.generate(valid_request)


def test_adapter_requires_generation_request(
    adapter: GeminiAdapter,
) -> None:
    with pytest.raises(TypeError, match="GenerationRequest"):
        adapter.generate("not a request")  # type: ignore[arg-type]


def test_adapter_requires_api_key() -> None:
    adapter = GeminiAdapter()

    with pytest.raises(AIProviderError, match="GEMINI_API_KEY"):
        adapter._create_client(10)


def test_generate_preserves_missing_api_key_error(
    valid_request: GenerationRequest,
) -> None:
    adapter = GeminiAdapter()

    with pytest.raises(AIProviderError, match="GEMINI_API_KEY is not configured"):
        adapter.generate(valid_request)


@pytest.mark.parametrize(
    ("api_key", "timeout"),
    [
        ("", 10),
        ("test-key", 0),
        ("test-key", -1),
    ],
)
def test_adapter_rejects_invalid_configuration(
    api_key: str,
    timeout: int,
) -> None:
    with pytest.raises(ValueError):
        GeminiAdapter(api_key=api_key, timeout=timeout)


def test_readiness_reports_available_model(
    adapter: GeminiAdapter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            list=lambda: [
                SimpleNamespace(name="models/gemini-test-model"),
                SimpleNamespace(name="models/another-model"),
            ]
        )
    )
    monkeypatch.setattr(adapter, "_create_client", lambda timeout: fake_client)

    result = adapter.check_readiness("gemini-test-model")

    assert result.status == "ready"
    assert result.service_available is True
    assert result.model_available is True


def test_readiness_reports_missing_model(
    adapter: GeminiAdapter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            list=lambda: [SimpleNamespace(name="models/another-model")]
        )
    )
    monkeypatch.setattr(adapter, "_create_client", lambda timeout: fake_client)

    result = adapter.check_readiness("gemini-test-model")

    assert result.status == "degraded"
    assert result.service_available is True
    assert result.model_available is False


def test_readiness_reports_missing_api_key() -> None:
    result = GeminiAdapter().check_readiness("gemini-test-model")

    assert result.status == "unavailable"
    assert result.service_available is False
    assert result.model_available is None


def test_readiness_reports_api_error_status(
    adapter: GeminiAdapter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_error = errors.APIError(503, {"message": "Service unavailable"})

    def fail_to_list_models():
        raise api_error

    fake_client = SimpleNamespace(models=SimpleNamespace(list=fail_to_list_models))
    monkeypatch.setattr(adapter, "_create_client", lambda timeout: fake_client)

    result = adapter.check_readiness("gemini-test-model")

    assert result.status == "unavailable"
    assert result.service_available is False
    assert result.model_available is None
    assert "HTTP 503" in result.message


def test_readiness_reports_api_failure(
    adapter: GeminiAdapter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_to_create_client(timeout: int):
        raise RuntimeError("simulated connection failure")

    monkeypatch.setattr(adapter, "_create_client", fail_to_create_client)

    result = adapter.check_readiness("gemini-test-model")

    assert result.status == "unavailable"
    assert result.service_available is False
    assert "RuntimeError" in result.message


@pytest.mark.parametrize(
    ("model_name", "timeout"),
    [
        ("", None),
        ("gemini-test-model", 0),
        ("gemini-test-model", -1),
    ],
)
def test_readiness_rejects_invalid_arguments(
    adapter: GeminiAdapter,
    model_name: str,
    timeout: int | None,
) -> None:
    with pytest.raises(ValueError):
        adapter.check_readiness(model_name, timeout)


def test_create_adapter_uses_application_configuration() -> None:
    from bio_toolkit.config import settings

    adapter = create_gemini_adapter()

    assert adapter.api_key == settings.gemini_api_key
    assert adapter.timeout == settings.gemini_timeout


def test_adapter_reports_blocked_response_with_finish_reason(
    adapter: GeminiAdapter,
    valid_request: GenerationRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BlockedResponse:
        candidates = [SimpleNamespace(finish_reason="SAFETY")]

        @property
        def text(self):
            raise ValueError("Response text is unavailable.")

    fake_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=Mock(return_value=BlockedResponse()))
    )
    monkeypatch.setattr(adapter, "_create_client", lambda timeout: fake_client)

    with pytest.raises(AIProviderError, match="finish reason: SAFETY"):
        adapter.generate(valid_request)


def test_adapter_normalizes_response_serialization_failure(
    adapter: GeminiAdapter,
    valid_request: GenerationRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class UnserializableResponse:
        text = "A valid response."
        candidates = []
        usage_metadata = None
        model_version = "gemini-test-model"

        @staticmethod
        def model_dump(**kwargs):
            raise RuntimeError("Serialization failed.")

    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=Mock(return_value=UnserializableResponse())
        )
    )
    monkeypatch.setattr(adapter, "_create_client", lambda timeout: fake_client)

    with pytest.raises(AIProviderError, match="metadata could not be normalized"):
        adapter.generate(valid_request)
