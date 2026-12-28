import json
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

import pytest

from bio_toolkit.ollama_readiness import check_ollama_readiness

MODEL_NAME = "qwen2.5:1.5b"
BASE_URL = "http://localhost:11434"


def mock_response(data: object) -> MagicMock:
    response = MagicMock()
    response.read.return_value = json.dumps(data).encode("utf-8")
    return response


@patch("bio_toolkit.ollama_readiness.urlopen")
def test_readiness_succeeds_when_model_is_available(
    mock_urlopen: MagicMock,
) -> None:
    mock_urlopen.return_value.__enter__.return_value = mock_response(
        {"models": [{"name": MODEL_NAME}]}
    )

    result = check_ollama_readiness(MODEL_NAME, BASE_URL)

    assert result.provider == "Ollama"
    assert result.model_name == MODEL_NAME
    assert result.status == "ready"
    assert result.service_available is True
    assert result.model_available is True
    assert "installed" in result.message


@patch("bio_toolkit.ollama_readiness.urlopen")
def test_readiness_reports_missing_model(
    mock_urlopen: MagicMock,
) -> None:
    mock_urlopen.return_value.__enter__.return_value = mock_response(
        {"models": [{"name": "llama3:latest"}]}
    )

    result = check_ollama_readiness(MODEL_NAME, BASE_URL)

    assert result.status == "degraded"
    assert result.service_available is True
    assert result.model_available is False
    assert "not installed" in result.message


@patch("bio_toolkit.ollama_readiness.urlopen")
def test_readiness_accepts_empty_model_inventory(
    mock_urlopen: MagicMock,
) -> None:
    mock_urlopen.return_value.__enter__.return_value = mock_response({"models": []})

    result = check_ollama_readiness(MODEL_NAME, BASE_URL)

    assert result.status == "degraded"
    assert result.service_available is True
    assert result.model_available is False


@patch("bio_toolkit.ollama_readiness.urlopen")
def test_readiness_ignores_malformed_model_entries(
    mock_urlopen: MagicMock,
) -> None:
    mock_urlopen.return_value.__enter__.return_value = mock_response(
        {
            "models": [
                None,
                {},
                {"name": ""},
                {"name": 123},
                {"name": MODEL_NAME},
            ]
        }
    )

    result = check_ollama_readiness(MODEL_NAME, BASE_URL)

    assert result.status == "ready"
    assert result.model_available is True


@patch("bio_toolkit.ollama_readiness.urlopen")
def test_readiness_uses_tags_endpoint_and_configured_timeout(
    mock_urlopen: MagicMock,
) -> None:
    mock_urlopen.return_value.__enter__.return_value = mock_response(
        {"models": [{"name": MODEL_NAME}]}
    )

    check_ollama_readiness(
        model_name=MODEL_NAME,
        base_url=f"{BASE_URL}/",
        timeout=30,
    )

    request = mock_urlopen.call_args.args[0]

    assert request.full_url == f"{BASE_URL}/api/tags"
    assert request.get_method() == "GET"
    assert request.get_header("Accept") == "application/json"
    assert mock_urlopen.call_args.kwargs["timeout"] == 30


@patch("bio_toolkit.ollama_readiness.urlopen")
@pytest.mark.parametrize(
    "error",
    [
        URLError("Connection refused"),
        TimeoutError("Request timed out"),
        OSError("Network unavailable"),
    ],
)
def test_readiness_reports_unreachable_service(
    mock_urlopen: MagicMock,
    error: Exception,
) -> None:
    mock_urlopen.side_effect = error

    result = check_ollama_readiness(MODEL_NAME, BASE_URL)

    assert result.status == "unavailable"
    assert result.service_available is False
    assert result.model_available is None
    assert "unavailable" in result.message


@patch("bio_toolkit.ollama_readiness.urlopen")
def test_readiness_reports_http_error(
    mock_urlopen: MagicMock,
) -> None:
    mock_urlopen.side_effect = HTTPError(
        url=f"{BASE_URL}/api/tags",
        code=500,
        msg="Internal Server Error",
        hdrs=MagicMock(),  # type: ignore[arg-type]
        fp=None,
    )

    result = check_ollama_readiness(MODEL_NAME, BASE_URL)

    assert result.status == "unavailable"
    assert result.service_available is False
    assert result.model_available is None
    assert "HTTP 500" in result.message


@patch("bio_toolkit.ollama_readiness.urlopen")
def test_readiness_reports_invalid_json(
    mock_urlopen: MagicMock,
) -> None:
    response = MagicMock()
    response.read.return_value = b"{invalid-json"
    mock_urlopen.return_value.__enter__.return_value = response

    result = check_ollama_readiness(MODEL_NAME, BASE_URL)

    assert result.status == "unavailable"
    assert result.service_available is False
    assert result.model_available is None
    assert "invalid JSON" in result.message


@patch("bio_toolkit.ollama_readiness.urlopen")
def test_readiness_reports_invalid_unicode(
    mock_urlopen: MagicMock,
) -> None:
    response = MagicMock()
    response.read.return_value = b"\xff\xfe"
    mock_urlopen.return_value.__enter__.return_value = response

    result = check_ollama_readiness(MODEL_NAME, BASE_URL)

    assert result.status == "unavailable"
    assert result.service_available is False
    assert result.model_available is None
    assert "invalid JSON" in result.message


@pytest.mark.parametrize(
    "response_data",
    [
        [],
        "invalid",
        None,
        {},
        {"models": None},
        {"models": {}},
        {"models": "invalid"},
    ],
)
@patch("bio_toolkit.ollama_readiness.urlopen")
def test_readiness_reports_invalid_model_inventory(
    mock_urlopen: MagicMock,
    response_data: object,
) -> None:
    mock_urlopen.return_value.__enter__.return_value = mock_response(response_data)

    result = check_ollama_readiness(MODEL_NAME, BASE_URL)

    assert result.status == "unavailable"
    assert result.service_available is False
    assert result.model_available is None
    assert "inventory" in result.message


@pytest.mark.parametrize(
    ("model_name", "base_url", "timeout", "message"),
    [
        ("", BASE_URL, 120, "model_name must be a non-empty string"),
        ("   ", BASE_URL, 120, "model_name must be a non-empty string"),
        (MODEL_NAME, "", 120, "base_url must be a non-empty string"),
        (MODEL_NAME, "   ", 120, "base_url must be a non-empty string"),
        (MODEL_NAME, BASE_URL, 0, "timeout must be a positive integer"),
        (MODEL_NAME, BASE_URL, -1, "timeout must be a positive integer"),
        (MODEL_NAME, BASE_URL, True, "timeout must be a positive integer"),
        (MODEL_NAME, BASE_URL, 1.5, "timeout must be a positive integer"),
    ],
)
def test_readiness_rejects_invalid_arguments(
    model_name: str,
    base_url: str,
    timeout: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        check_ollama_readiness(model_name, base_url, timeout)


def test_readiness_rejects_non_string_model_name() -> None:
    with pytest.raises(ValueError, match="model_name must be a non-empty string"):
        check_ollama_readiness(123, BASE_URL)  # type: ignore[arg-type]


def test_readiness_rejects_non_string_base_url() -> None:
    with pytest.raises(ValueError, match="base_url must be a non-empty string"):
        check_ollama_readiness(MODEL_NAME, 123)  # type: ignore[arg-type]
