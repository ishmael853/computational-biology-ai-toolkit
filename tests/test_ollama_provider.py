import json
from io import BytesIO
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

import pytest

from bio_toolkit.ollama_provider import (
    DEFAULT_MAX_RESPONSE_BYTES,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    MAX_ERROR_BODY_BYTES,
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
    response_bytes = json.dumps(response_data).encode()

    mock_response = MagicMock()
    mock_response.__enter__.return_value = mock_response
    mock_response.read.return_value = response_bytes
    mock_urlopen.return_value = mock_response

    result = generate_ollama_response("Calculate GC content.")

    assert result == response_data
    mock_response.read.assert_called_once_with(DEFAULT_MAX_RESPONSE_BYTES + 1)

    request = mock_urlopen.call_args.args[0]
    payload = json.loads(request.data.decode())

    assert request.full_url == f"{DEFAULT_OLLAMA_URL}/api/chat"
    assert payload["model"] == DEFAULT_OLLAMA_MODEL
    assert payload["stream"] is False
    assert payload["format"] == "json"


@patch("bio_toolkit.ollama_provider.urlopen")
def test_generation_options_are_serialized(mock_urlopen):
    response_data = mock_ollama_response()
    mock_response = MagicMock()
    mock_response.__enter__.return_value = mock_response
    mock_response.read.return_value = json.dumps(response_data).encode()
    mock_urlopen.return_value = mock_response
    generate_ollama_response("Calculate GC content.", temperature=0.0, seed=42)
    request = mock_urlopen.call_args.args[0]
    payload = json.loads(request.data.decode())
    assert payload["options"] == {"temperature": 0.0, "seed": 42}


@patch("bio_toolkit.ollama_provider.urlopen")
def test_generation_options_are_omitted_by_default(mock_urlopen):
    response_data = mock_ollama_response()
    mock_response = MagicMock()
    mock_response.__enter__.return_value = mock_response
    mock_response.read.return_value = json.dumps(response_data).encode()
    mock_urlopen.return_value = mock_response
    generate_ollama_response("Calculate GC content.")
    request = mock_urlopen.call_args.args[0]
    payload = json.loads(request.data.decode())
    assert "options" not in payload


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": -0.1},
        {"temperature": True},
        {"temperature": float("inf")},
        {"temperature": float("nan")},
        {"seed": -1},
        {"seed": True},
        {"seed": 1.5},
    ],
)
def test_generation_options_reject_invalid_values(kwargs):
    with pytest.raises(ValueError):
        generate_ollama_response("Calculate GC content.", **kwargs)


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
        ({"prompt": "Calculate", "max_response_bytes": 0}, "max_response_bytes"),
        ({"prompt": "Calculate", "max_response_bytes": -1}, "max_response_bytes"),
        ({"prompt": "Calculate", "max_response_bytes": True}, "max_response_bytes"),
        ({"prompt": "Calculate", "max_response_bytes": 1.5}, "max_response_bytes"),
        ({"prompt": "Calculate", "max_response_bytes": "1024"}, "max_response_bytes"),
    ],
)
def test_generate_ollama_response_rejects_invalid_inputs(kwargs, message):
    with pytest.raises(ValueError, match=message):
        generate_ollama_response(**kwargs)


@patch("bio_toolkit.ollama_provider.urlopen")
def test_generate_ollama_response_accepts_response_exactly_at_limit(mock_urlopen):
    response_data = mock_ollama_response()
    response_bytes = json.dumps(response_data).encode()
    limit = len(response_bytes)

    mock_response = MagicMock()
    mock_response.__enter__.return_value = mock_response
    mock_response.read.return_value = response_bytes
    mock_urlopen.return_value = mock_response

    result = generate_ollama_response(
        "Calculate GC content.",
        max_response_bytes=limit,
    )

    assert result == response_data
    mock_response.read.assert_called_once_with(limit + 1)


@patch("bio_toolkit.ollama_provider.urlopen")
def test_generate_ollama_response_rejects_oversized_response(mock_urlopen):
    response_data = mock_ollama_response()
    response_bytes = json.dumps(response_data).encode()
    limit = len(response_bytes) - 1

    mock_response = MagicMock()
    mock_response.__enter__.return_value = mock_response
    mock_response.read.return_value = response_bytes
    mock_urlopen.return_value = mock_response

    with pytest.raises(OllamaProviderError, match="exceeded the configured size limit"):
        generate_ollama_response(
            "Calculate GC content.",
            max_response_bytes=limit,
        )

    mock_response.read.assert_called_once_with(limit + 1)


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
def test_generate_ollama_response_bounds_http_error_body(mock_urlopen):
    class TrackingBytesIO(BytesIO):
        def __init__(self, content):
            super().__init__(content)
            self.read_sizes = []

        def read(self, size=-1):
            self.read_sizes.append(size)
            return super().read(size)

    error_body = b"E" * (MAX_ERROR_BODY_BYTES * 2)
    error_stream = TrackingBytesIO(error_body)

    error = HTTPError(
        url="http://localhost:11434/api/chat",
        code=500,
        msg="Internal Server Error",
        hdrs=None,
        fp=error_stream,
    )
    mock_urlopen.side_effect = error

    with pytest.raises(OllamaProviderError, match="error response truncated"):
        generate_ollama_response("Calculate GC content.")

    assert error_stream.read_sizes == [MAX_ERROR_BODY_BYTES]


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
def test_generate_ollama_response_uses_custom_configuration(mock_urlopen):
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
        max_response_bytes=2048,
    )

    request = mock_urlopen.call_args.args[0]
    payload = json.loads(request.data.decode())

    assert request.full_url == "http://127.0.0.1:11434/api/chat"
    assert payload["model"] == "custom-model"
    assert mock_urlopen.call_args.kwargs["timeout"] == 60
    mock_response.read.assert_called_once_with(2049)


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
