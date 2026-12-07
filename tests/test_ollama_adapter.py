from unittest.mock import patch

import pytest

from bio_toolkit.ollama_adapter import OllamaAdapter
from bio_toolkit.provider_interface import (
    AIProviderError,
    GenerationRequest,
)


@pytest.fixture
def adapter() -> OllamaAdapter:
    return OllamaAdapter(base_url="http://localhost:11434")


@pytest.fixture
def valid_request() -> GenerationRequest:
    return GenerationRequest(
        prompt="Explain DNA replication.",
        model_name="qwen2.5:1.5b",
        timeout=30,
    )


def test_adapter_normalizes_ollama_response(
    adapter: OllamaAdapter,
    valid_request: GenerationRequest,
) -> None:
    raw_response = {
        "model": "qwen2.5:1.5b",
        "message": {"role": "assistant", "content": "DNA replication copies DNA."},
        "prompt_eval_count": 12,
        "eval_count": 20,
        "done_reason": "stop",
    }

    with patch(
        "bio_toolkit.ollama_adapter.generate_ollama_response",
        return_value=raw_response,
    ):
        response = adapter.generate(valid_request)

    assert response.provider == "Ollama"
    assert response.model_name == "qwen2.5:1.5b"
    assert response.content == "DNA replication copies DNA."
    assert response.raw_response is raw_response
    assert response.usage == {
        "prompt_eval_count": 12,
        "eval_count": 20,
    }
    assert response.finish_reason == "stop"


def test_adapter_uses_requested_model_when_response_omits_model(
    adapter: OllamaAdapter,
    valid_request: GenerationRequest,
) -> None:
    raw_response = {
        "message": {"content": "A valid response."},
    }

    with patch(
        "bio_toolkit.ollama_adapter.generate_ollama_response",
        return_value=raw_response,
    ):
        response = adapter.generate(valid_request)

    assert response.model_name == valid_request.model_name


def test_adapter_handles_missing_optional_metadata(
    adapter: OllamaAdapter,
    valid_request: GenerationRequest,
) -> None:
    raw_response = {
        "model": "qwen2.5:1.5b",
        "message": {"content": "A valid response."},
    }

    with patch(
        "bio_toolkit.ollama_adapter.generate_ollama_response",
        return_value=raw_response,
    ):
        response = adapter.generate(valid_request)

    assert response.usage == {}
    assert response.finish_reason is None


def test_adapter_rejects_missing_message(
    adapter: OllamaAdapter,
    valid_request: GenerationRequest,
) -> None:
    with patch(
        "bio_toolkit.ollama_adapter.generate_ollama_response",
        return_value={},
    ):
        with pytest.raises(AIProviderError, match="message object"):
            adapter.generate(valid_request)


def test_adapter_rejects_invalid_message(
    adapter: OllamaAdapter,
    valid_request: GenerationRequest,
) -> None:
    with patch(
        "bio_toolkit.ollama_adapter.generate_ollama_response",
        return_value={"message": "invalid"},
    ):
        with pytest.raises(AIProviderError, match="message object"):
            adapter.generate(valid_request)


@pytest.mark.parametrize("content", ["", "   ", None, 123])
def test_adapter_rejects_invalid_content(
    adapter: OllamaAdapter,
    valid_request: GenerationRequest,
    content: object,
) -> None:
    with patch(
        "bio_toolkit.ollama_adapter.generate_ollama_response",
        return_value={"message": {"content": content}},
    ):
        with pytest.raises(AIProviderError, match="message content"):
            adapter.generate(valid_request)


def test_adapter_translates_ollama_provider_error(
    adapter: OllamaAdapter,
    valid_request: GenerationRequest,
) -> None:
    from bio_toolkit.ollama_provider import OllamaProviderError

    with patch(
        "bio_toolkit.ollama_adapter.generate_ollama_response",
        side_effect=OllamaProviderError("Connection failed."),
    ):
        with pytest.raises(AIProviderError, match="Connection failed"):
            adapter.generate(valid_request)


def test_adapter_rejects_invalid_request_type(
    adapter: OllamaAdapter,
) -> None:
    with pytest.raises(TypeError, match="GenerationRequest"):
        adapter.generate("invalid")  # type: ignore[arg-type]


@pytest.mark.parametrize("base_url", ["", "   "])
def test_adapter_rejects_empty_base_url(base_url: str) -> None:
    with pytest.raises(ValueError, match="base_url"):
        OllamaAdapter(base_url=base_url)
