import json
import logging
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from bio_toolkit.provider_interface import ProviderReadiness

logger = logging.getLogger(__name__)


def check_ollama_readiness(
    model_name: str,
    base_url: str,
    timeout: int = 120,
) -> ProviderReadiness:
    """Check Ollama service availability and configured model availability."""

    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string.")

    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a non-empty string.")

    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        raise ValueError("timeout must be a positive integer.")

    request = Request(
        url=f"{base_url.rstrip('/')}/api/tags",
        headers={"Accept": "application/json"},
        method="GET",
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            response_data = json.loads(response.read().decode("utf-8"))

    except HTTPError as exc:
        logger.warning("Ollama readiness check returned HTTP %s.", exc.code)
        return ProviderReadiness(
            provider="Ollama",
            model_name=model_name,
            status="unavailable",
            service_available=False,
            model_available=None,
            message=f"Ollama returned HTTP {exc.code} during readiness check.",
        )

    except (URLError, TimeoutError, OSError) as exc:
        logger.warning(
            "Ollama readiness check failed (%s).",
            type(exc).__name__,
        )
        return ProviderReadiness(
            provider="Ollama",
            model_name=model_name,
            status="unavailable",
            service_available=False,
            model_available=None,
            message="Ollama service is unavailable or could not be reached.",
        )

    except json.JSONDecodeError, UnicodeDecodeError:
        return ProviderReadiness(
            provider="Ollama",
            model_name=model_name,
            status="unavailable",
            service_available=False,
            model_available=None,
            message="Ollama returned an invalid JSON response.",
        )

    if not isinstance(response_data, dict):
        return ProviderReadiness(
            provider="Ollama",
            model_name=model_name,
            status="unavailable",
            service_available=False,
            model_available=None,
            message="Ollama returned an invalid model inventory.",
        )

    models = response_data.get("models")

    if not isinstance(models, list):
        return ProviderReadiness(
            provider="Ollama",
            model_name=model_name,
            status="unavailable",
            service_available=False,
            model_available=None,
            message="Ollama model inventory is missing a valid models list.",
        )

    available_models = {
        model["name"]
        for model in models
        if isinstance(model, dict)
        and isinstance(model.get("name"), str)
        and model["name"].strip()
    }

    if model_name in available_models:
        return ProviderReadiness(
            provider="Ollama",
            model_name=model_name,
            status="ready",
            service_available=True,
            model_available=True,
            message="Ollama service is available and the requested model is installed.",
        )

    return ProviderReadiness(
        provider="Ollama",
        model_name=model_name,
        status="degraded",
        service_available=True,
        model_available=False,
        message=(
            "Ollama service is available, but the requested model " "is not installed."
        ),
    )
