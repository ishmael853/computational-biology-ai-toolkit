"""Tests for the package-level public API."""

import bio_toolkit


def test_public_api_exports_expected_functions():
    assert callable(bio_toolkit.configure_logging)
    assert callable(bio_toolkit.run_ollama_benchmark)
    assert callable(bio_toolkit.check_provider_readiness)
    assert callable(bio_toolkit.count_kmers)
    assert callable(bio_toolkit.analyze_kmers)
    assert callable(bio_toolkit.analyze_kmer_sizes)
    assert callable(bio_toolkit.analyze_kmer_fasta)
    assert callable(bio_toolkit.compare_kmer_profiles)


def test_public_api_exports_readiness_model():
    assert bio_toolkit.ProviderReadiness.__name__ == "ProviderReadiness"


def test_public_api_defines_all_exports():
    assert bio_toolkit.__all__ == [
        "ProviderReadiness",
        "analyze_kmer_fasta",
        "analyze_kmer_sizes",
        "analyze_kmers",
        "check_provider_readiness",
        "compare_kmer_profiles",
        "configure_logging",
        "count_kmers",
        "run_ollama_benchmark",
    ]
