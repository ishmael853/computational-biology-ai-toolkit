from typing import Any

from bio_toolkit.config import settings
from bio_toolkit.provider_interface import (
    AIProviderError,
    GenerationRequest,
    GenerationResponse,
    ProviderReadiness,
)


class GeminiAdapter:
    """Adapts Google's Gemini API to the common AI provider interface."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        timeout: int = 120,
    ) -> None:
        if api_key is not None and (
            not isinstance(api_key, str) or not api_key.strip()
        ):
            raise ValueError("api_key must be a non-empty string or None.")

        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
            raise ValueError("timeout must be a positive integer.")

        self.api_key = api_key.strip() if api_key else None
        self.timeout = timeout

    def _create_client(self, timeout: int) -> Any:
        """Create an SDK client with the requested HTTP timeout."""

        if not self.api_key:
            raise AIProviderError("GEMINI_API_KEY is not configured.")

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise AIProviderError(
                "Gemini support requires the optional 'gemini' dependency. "
                "Install it with: pip install -e '.[gemini]'"
            ) from exc

        return genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=timeout * 1000),
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Generate a standardized response using Gemini."""

        if not isinstance(request, GenerationRequest):
            raise TypeError("request must be a GenerationRequest instance.")

        try:
            from google.genai import errors, types
        except ImportError as exc:
            raise AIProviderError(
                "Gemini support requires the optional 'gemini' dependency. "
                "Install it with: pip install -e '.[gemini]'"
            ) from exc

        config_values: dict[str, Any] = {}
        if request.temperature is not None:
            config_values["temperature"] = request.temperature
        if request.seed is not None:
            config_values["seed"] = request.seed

        try:
            client = self._create_client(request.timeout)
            response = client.models.generate_content(
                model=request.model_name,
                contents=request.prompt,
                config=types.GenerateContentConfig(**config_values)
                if config_values
                else None,
            )
        except errors.APIError as exc:
            raise AIProviderError(
                f"Gemini API request failed (HTTP {exc.code}): {exc}"
            ) from exc
        except AIProviderError:
            raise
        except Exception as exc:
            raise AIProviderError(
                f"Gemini request failed ({type(exc).__name__})."
            ) from exc

        finish_reason = None

        try:
            candidates = getattr(response, "candidates", None) or []
            if candidates and candidates[0].finish_reason is not None:
                finish_reason_value = candidates[0].finish_reason
                finish_reason = str(
                    getattr(finish_reason_value, "value", finish_reason_value)
                )

            content = response.text
        except Exception as exc:
            reason_detail = (
                f" (finish reason: {finish_reason})" if finish_reason else ""
            )
            raise AIProviderError(
                f"Gemini returned no usable response text{reason_detail}."
            ) from exc

        if not isinstance(content, str) or not content.strip():
            reason_detail = (
                f" (finish reason: {finish_reason})" if finish_reason else ""
            )
            raise AIProviderError(
                f"Gemini returned empty or invalid response content{reason_detail}."
            )

        try:
            raw_response = response.model_dump(mode="json", exclude_none=True)
            usage_metadata = response.usage_metadata
            usage = (
                usage_metadata.model_dump(mode="json", exclude_none=True)
                if usage_metadata is not None
                else None
            )
            model_name = response.model_version or request.model_name
        except Exception as exc:
            raise AIProviderError(
                "Gemini response metadata could not be normalized."
            ) from exc

        if not isinstance(raw_response, dict):
            raise AIProviderError("Gemini returned an invalid response structure.")

        return GenerationResponse(
            provider="Gemini",
            model_name=model_name,
            content=content,
            raw_response=raw_response,
            usage=usage,
            finish_reason=finish_reason,
        )

    def check_readiness(
        self,
        model_name: str,
        timeout: int | None = None,
    ) -> ProviderReadiness:
        """Check API availability and requested model accessibility."""

        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        selected_timeout = self.timeout if timeout is None else timeout
        if (
            isinstance(selected_timeout, bool)
            or not isinstance(selected_timeout, int)
            or selected_timeout <= 0
        ):
            raise ValueError("timeout must be a positive integer.")

        if not self.api_key:
            return ProviderReadiness(
                provider="Gemini",
                model_name=model_name,
                status="unavailable",
                service_available=False,
                model_available=None,
                message="GEMINI_API_KEY is not configured.",
            )

        try:
            from google.genai import errors
        except ImportError:
            return ProviderReadiness(
                provider="Gemini",
                model_name=model_name,
                status="unavailable",
                service_available=False,
                model_available=None,
                message=(
                    "Gemini support requires the optional 'gemini' dependency. "
                    "Install it with: pip install -e '.[gemini]'"
                ),
            )

        try:
            client = self._create_client(selected_timeout)
            available_models = {
                model.name.removeprefix("models/")
                for model in client.models.list()
                if isinstance(model.name, str) and model.name.strip()
            }
        except errors.APIError as exc:
            return ProviderReadiness(
                provider="Gemini",
                model_name=model_name,
                status="unavailable",
                service_available=False,
                model_available=None,
                message=f"Gemini API returned HTTP {exc.code} during readiness check.",
            )
        except Exception as exc:
            return ProviderReadiness(
                provider="Gemini",
                model_name=model_name,
                status="unavailable",
                service_available=False,
                model_available=None,
                message=(f"Gemini API could not be reached ({type(exc).__name__})."),
            )

        normalized_model = model_name.removeprefix("models/")
        if normalized_model in available_models:
            return ProviderReadiness(
                provider="Gemini",
                model_name=model_name,
                status="ready",
                service_available=True,
                model_available=True,
                message="Gemini API is available and the requested model is listed.",
            )

        return ProviderReadiness(
            provider="Gemini",
            model_name=model_name,
            status="degraded",
            service_available=True,
            model_available=False,
            message=(
                "Gemini API is available, but the requested model "
                "was not found in the model inventory."
            ),
        )


def create_gemini_adapter() -> GeminiAdapter:
    """Create a Gemini adapter using application configuration."""

    return GeminiAdapter(
        api_key=settings.gemini_api_key,
        timeout=settings.gemini_timeout,
    )
