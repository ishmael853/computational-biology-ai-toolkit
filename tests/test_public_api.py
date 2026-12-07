"""Tests for the package-level public API."""

import bio_toolkit


def test_public_api_exports_expected_functions():
    assert callable(bio_toolkit.configure_logging)
    assert callable(bio_toolkit.run_ollama_benchmark)
    assert callable(bio_toolkit.check_provider_readiness)


def test_public_api_exports_readiness_model():
    assert bio_toolkit.ProviderReadiness.__name__ == "ProviderReadiness"


def test_public_api_defines_all_exports():
    assert bio_toolkit.__all__ == [
        "ProviderReadiness",
        "check_provider_readiness",
        "configure_logging",
        "run_ollama_benchmark",
    ]
