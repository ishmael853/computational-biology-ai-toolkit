import json
import logging
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from bio_toolkit.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = settings.ollama_base_url
DEFAULT_OLLAMA_MODEL = settings.ollama_model
DEFAULT_TIMEOUT = settings.ollama_timeout


class OllamaProviderError(Exception):
    """Raised when communication with the Ollama provider fails."""


def generate_ollama_response(
    prompt: str,
    model_name: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """
    Generate a response using a locally running Ollama model.

    Streaming is disabled to provide a single predictable JSON response.
    """

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string.")

    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string.")

    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a non-empty string.")

    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        raise ValueError("timeout must be a positive integer.")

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

    logger.info("Sending generation request to Ollama using model '%s'.", model_name)

    request = Request(
        url=f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            response_data = json.loads(response.read().decode("utf-8"))

    except HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")

        logger.warning("Ollama returned HTTP status %s.", exc.code)

        raise OllamaProviderError(
            f"Ollama returned HTTP {exc.code}: {details}"
        ) from exc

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
