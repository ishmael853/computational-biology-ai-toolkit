import json
from io import BytesIO
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

import pytest

from bio_toolkit.ollama_provider import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    OllamaProviderError,
    generate_ollama_response,
)


def mock_ollama_response(content=""):
    return {
        "model": DEFAULT_OLLAMA_MODEL,
        "message": {
            "role": "assistant",
            "content": content or '{"answer": 50.0}',
        },
        "done": True,
    }


@patch("bio_toolkit.ollama_provider.urlopen")
def test_generate_ollama_response_success(mock_urlopen):
    response_data = mock_ollama_response()
    mock_response = MagicMock()
    mock_response.__enter__.return_value = mock_response
    mock_response.read.return_value = json.dumps(response_data).encode()

    mock_urlopen.return_value = mock_response

    result = generate_ollama_response("Calculate GC content.")

    assert result == response_data

    request = mock_urlopen.call_args.args[0]
    payload = json.loads(request.data.decode())

    assert request.full_url == f"{DEFAULT_OLLAMA_URL}/api/chat"
    assert payload["model"] == DEFAULT_OLLAMA_MODEL
    assert payload["stream"] is False
    assert payload["format"] == "json"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"prompt": ""}, "prompt"),
        ({"prompt": "   "}, "prompt"),
        ({"prompt": None}, "prompt"),
        ({"prompt": "Calculate", "model_name": ""}, "model_name"),
        ({"prompt": "Calculate", "model_name": "  "}, "model_name"),
        ({"prompt": "Calculate", "base_url": ""}, "base_url"),
        ({"prompt": "Calculate", "base_url": "  "}, "base_url"),
        ({"prompt": "Calculate", "timeout": 0}, "timeout"),
        ({"prompt": "Calculate", "timeout": -1}, "timeout"),
        ({"prompt": "Calculate", "timeout": True}, "timeout"),
        ({"prompt": "Calculate", "timeout": 1.5}, "timeout"),
    ],
)
def test_generate_ollama_response_rejects_invalid_inputs(kwargs, message):
    with pytest.raises(ValueError, match=message):
        generate_ollama_response(**kwargs)


@patch("bio_toolkit.ollama_provider.urlopen")
def test_generate_ollama_response_http_error(mock_urlopen):
    error = HTTPError(
        url="http://localhost:11434/api/chat",
        code=500,
        msg="Internal Server Error",
        hdrs=None,
        fp=BytesIO(b"Server failure"),
    )
    mock_urlopen.side_effect = error

    with pytest.raises(OllamaProviderError, match="HTTP 500"):
        generate_ollama_response("Calculate GC content.")


@patch("bio_toolkit.ollama_provider.urlopen")
def test_generate_ollama_response_connection_error(mock_urlopen):
    mock_urlopen.side_effect = URLError("Connection refused")

    with pytest.raises(OllamaProviderError, match="Could not communicate"):
        generate_ollama_response("Calculate GC content.")


@patch("bio_toolkit.ollama_provider.urlopen")
def test_generate_ollama_response_timeout(mock_urlopen):
    mock_urlopen.side_effect = TimeoutError("Request timed out")

    with pytest.raises(OllamaProviderError, match="Could not communicate"):
        generate_ollama_response("Calculate GC content.")


@pytest.mark.parametrize(
    "response_content",
    [
        b"not-json",
        b"\xff",
        b"[]",
        b'{"unexpected": "response"}',
        b'{"message": null}',
        b'{"message": {"content": ""}}',
        b'{"message": {"content": null}}',
    ],
)
@patch("bio_toolkit.ollama_provider.urlopen")
def test_generate_ollama_response_rejects_invalid_responses(
    mock_urlopen, response_content
):
    mock_response = MagicMock()
    mock_response.__enter__.return_value = mock_response
    mock_response.read.return_value = response_content
    mock_urlopen.return_value = mock_response

    with pytest.raises(OllamaProviderError):
        generate_ollama_response("Calculate GC content.")


@patch("bio_toolkit.ollama_provider.urlopen")
def test_generate_ollama_response_uses_custom_configuration(
    mock_urlopen,
):
    response_data = mock_ollama_response()
    mock_response = MagicMock()
    mock_response.__enter__.return_value = mock_response
    mock_response.read.return_value = json.dumps(response_data).encode()
    mock_urlopen.return_value = mock_response

    generate_ollama_response(
        prompt="Calculate GC content.",
        model_name="custom-model",
        base_url="http://127.0.0.1:11434/",
        timeout=60,
    )

    request = mock_urlopen.call_args.args[0]
    payload = json.loads(request.data.decode())

    assert request.full_url == "http://127.0.0.1:11434/api/chat"
    assert payload["model"] == "custom-model"
    assert mock_urlopen.call_args.kwargs["timeout"] == 60


@patch("bio_toolkit.ollama_provider.urlopen")
def test_generate_ollama_response_logs_request_safely(mock_urlopen, caplog):
    response_data = mock_ollama_response()
    mock_response = MagicMock()
    mock_response.__enter__.return_value = mock_response
    mock_response.read.return_value = json.dumps(response_data).encode()
    mock_urlopen.return_value = mock_response

    prompt = "PRIVATE_TEST_PROMPT_DO_NOT_LOG"

    with caplog.at_level("INFO", logger="bio_toolkit.ollama_provider"):
        generate_ollama_response(prompt)

    assert "Sending generation request to Ollama" in caplog.text
    assert DEFAULT_OLLAMA_MODEL in caplog.text
    assert prompt not in caplog.text
