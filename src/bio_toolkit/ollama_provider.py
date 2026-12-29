import json
import logging
import math
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from bio_toolkit.config import settings

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = settings.ollama_base_url
DEFAULT_OLLAMA_MODEL = settings.ollama_model
DEFAULT_TIMEOUT = settings.ollama_timeout
DEFAULT_MAX_RESPONSE_BYTES = settings.ollama_max_response_bytes
MAX_ERROR_BODY_BYTES = 4096


class OllamaProviderError(Exception):
    """Raised when communication with the Ollama provider fails."""


def _read_bounded_response(response: Any, max_bytes: int) -> bytes:
    """Read an HTTP response without exceeding the configured memory limit."""

    response_data = response.read(max_bytes + 1)

    if len(response_data) > max_bytes:
        raise OllamaProviderError("Ollama response exceeded the configured size limit.")

    return response_data


def generate_ollama_response(
    prompt: str,
    model_name: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = DEFAULT_TIMEOUT,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    temperature: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """
    Generate a response using a locally running Ollama model.

    Streaming is disabled to provide a single predictable JSON response.
    HTTP response bodies are read using a configurable byte limit.
    """

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string.")

    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string.")

    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a non-empty string.")

    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        raise ValueError("timeout must be a positive integer.")

    if (
        isinstance(max_response_bytes, bool)
        or not isinstance(max_response_bytes, int)
        or max_response_bytes <= 0
    ):
        raise ValueError("max_response_bytes must be a positive integer.")

    if temperature is not None and (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0
    ):
        raise ValueError("temperature must be a finite non-negative number or None.")

    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
    ):
        raise ValueError("seed must be a non-negative integer or None.")

    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "stream": False,
        "format": "json",
    }

    options: dict[str, int | float] = {}
    if temperature is not None:
        options["temperature"] = temperature
    if seed is not None:
        options["seed"] = seed
    if options:
        payload["options"] = options

    logger.info("Sending generation request to Ollama using model '%s'.", model_name)

    request = Request(
        url=f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            response_bytes = _read_bounded_response(
                response,
                max_response_bytes,
            )

        response_data = json.loads(response_bytes.decode("utf-8"))

    except HTTPError as exc:
        error_body = exc.read(MAX_ERROR_BODY_BYTES)
        details = error_body.decode("utf-8", errors="replace")

        if len(error_body) == MAX_ERROR_BODY_BYTES:
            details += " [error response truncated]"

        logger.warning("Ollama returned HTTP status %s.", exc.code)

        raise OllamaProviderError(
            f"Ollama returned HTTP {exc.code}: {details}"
        ) from exc

    except OllamaProviderError:
        raise

    except (URLError, TimeoutError, OSError) as exc:
        logger.warning("Could not communicate with Ollama (%s).", type(exc).__name__)
        raise OllamaProviderError(f"Could not communicate with Ollama: {exc}") from exc

    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.warning("Ollama returned an invalid JSON response.")
        raise OllamaProviderError("Ollama returned an invalid JSON response.") from exc

    if not isinstance(response_data, dict):
        raise OllamaProviderError("Ollama response must be a JSON object.")

    message = response_data.get("message")

    if not isinstance(message, dict):
        raise OllamaProviderError("Ollama response is missing its message object.")

    content = message.get("content")

    if not isinstance(content, str) or not content.strip():
        raise OllamaProviderError("Ollama returned empty or invalid message content.")

    return response_data
