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
    assert callable(bio_toolkit.analyze_protein_secondary_structure)
    assert callable(bio_toolkit.analyze_protein_secondary_structure_fasta)
    assert callable(bio_toolkit.analyze_rna_secondary_structure)
    assert callable(bio_toolkit.analyze_rna_stems)
    assert callable(bio_toolkit.parse_dot_bracket)
    assert callable(bio_toolkit.validate_rna_structure)
    assert callable(bio_toolkit.load_expression_matrix)
    assert callable(bio_toolkit.calculate_tpm)
    assert callable(bio_toolkit.calculate_fpkm)
    assert callable(bio_toolkit.analyze_gene_expression)
    assert callable(bio_toolkit.calculate_log2_fold_change)


def test_public_api_exports_readiness_model():
    assert bio_toolkit.ProviderReadiness.__name__ == "ProviderReadiness"


def test_public_api_defines_all_exports():
    assert bio_toolkit.__all__ == [
        "ProviderReadiness",
        "analyze_gene_expression",
        "analyze_kmer_fasta",
        "analyze_kmer_sizes",
        "analyze_kmers",
        "analyze_protein_secondary_structure",
        "analyze_protein_secondary_structure_fasta",
        "analyze_rna_secondary_structure",
        "analyze_rna_stems",
        "calculate_fpkm",
        "calculate_log2_fold_change",
        "calculate_tpm",
        "check_provider_readiness",
        "compare_kmer_profiles",
        "configure_logging",
        "count_kmers",
        "load_expression_matrix",
        "parse_dot_bracket",
        "run_ollama_benchmark",
        "validate_rna_structure",
    ]
