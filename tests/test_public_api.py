"""Tests for the package-level public API."""

import bio_toolkit


def test_public_api_exports_expected_functions():
    assert callable(bio_toolkit.configure_logging)
    assert callable(bio_toolkit.run_ollama_benchmark)


def test_public_api_defines_all_exports():
    assert bio_toolkit.__all__ == [
        "configure_logging",
        "run_ollama_benchmark",
    ]
