import pytest
from Bio.Seq import Seq

from bio_toolkit.codon_analyzer import (
    analyze_codon_usage,
    analyze_codon_usage_fasta,
    calculate_codon_counts,
    calculate_codon_frequencies,
    calculate_rscu,
)


def test_codon_counts():
    counts = calculate_codon_counts("ATGATGGCTTAA")
    assert counts["ATG"] == 2
    assert counts["GCT"] == 1
    assert counts["TAA"] == 1
    assert sum(counts.values()) == 4


def test_codon_counts_include_zero_frequency_codons():
    counts = calculate_codon_counts("ATG")
    assert len(counts) == 64
    assert counts["AAA"] == 0


def test_codon_counts_accept_biopython_sequence():
    assert calculate_codon_counts(Seq("ATGGCT"))["ATG"] == 1


def test_codon_counts_are_case_insensitive():
    assert calculate_codon_counts("atggct") == calculate_codon_counts("ATGGCT")


def test_codon_frequencies():
    frequencies = calculate_codon_frequencies("ATGATGGCT")
    assert frequencies["ATG"] == pytest.approx(66.67)
    assert frequencies["GCT"] == pytest.approx(33.33)


def test_codon_frequencies_sum_to_approximately_100():
    frequencies = calculate_codon_frequencies("ATGATGGCTTAA")
    assert sum(frequencies.values()) == pytest.approx(100.0, abs=0.03)


def test_rscu_for_equally_used_synonymous_codons():
    rscu = calculate_rscu("GCTGCC")
    assert rscu["GCT"] == pytest.approx(2.0)
    assert rscu["GCC"] == pytest.approx(2.0)


def test_rscu_for_single_used_synonymous_codon():
    rscu = calculate_rscu("GCT")
    assert rscu["GCT"] == pytest.approx(4.0)


def test_rscu_for_unused_synonymous_codons():
    rscu = calculate_rscu("ATG")
    assert rscu["GCT"] == 0.0
    assert rscu["GCC"] == 0.0


def test_rscu_excludes_stop_codons():
    rscu = calculate_rscu("ATGTAA")
    assert "TAA" not in rscu
    assert "TAG" not in rscu
    assert "TGA" not in rscu


def test_analysis_returns_expected_statistics():
    result = analyze_codon_usage("gene1", "ATGGCTGCTTAA")

    assert result["sequence_id"] == "gene1"
    assert result["length"] == 12
    assert result["codon_count"] == 4
    assert result["codon_counts"]["GCT"] == 2
    assert result["stop_count"] == 1
    assert result["GC3"] == pytest.approx(25.0)
    assert result["genetic_code"] == 1


def test_gc3_calculation():
    result = analyze_codon_usage("gene1", "ATGGCTGCC")
    assert result["GC3"] == pytest.approx(66.67)


def test_analysis_accepts_alternative_genetic_code():
    result = analyze_codon_usage("gene1", "ATGTGA", table=2)
    assert result["stop_count"] == 0
    assert result["genetic_code"] == 2


def test_analysis_accepts_genetic_code_name():
    result = analyze_codon_usage("gene1", "ATGTGA", table="Vertebrate Mitochondrial")
    assert result["genetic_code"] == 2
    assert result["stop_count"] == 0


def test_analysis_rejects_invalid_sequence_id():
    with pytest.raises(ValueError, match="sequence_id"):
        analyze_codon_usage("", "ATG")


@pytest.mark.parametrize("sequence", [None, 123, [], object()])
def test_invalid_sequence_type_is_rejected(sequence):
    with pytest.raises(TypeError, match="sequence"):
        calculate_codon_counts(sequence)


@pytest.mark.parametrize("sequence", ["", "   "])
def test_empty_sequence_is_rejected(sequence):
    with pytest.raises(ValueError, match="empty"):
        calculate_codon_counts(sequence)


@pytest.mark.parametrize("sequence", ["ATX", "ATGNNN", "ATGXYZ", "ATG UUU"])
def test_invalid_nucleotide_symbols_are_rejected(sequence):
    with pytest.raises(ValueError, match="Invalid DNA characters"):
        calculate_codon_counts(sequence)


@pytest.mark.parametrize("sequence", ["A", "AT", "ATGA"])
def test_incomplete_codons_are_rejected(sequence):
    with pytest.raises(ValueError, match="divisible by three"):
        calculate_codon_counts(sequence)


@pytest.mark.parametrize("table", [0, 999, -1, True, "unknown"])
def test_invalid_genetic_code_is_rejected(table):
    with pytest.raises(ValueError, match="genetic code"):
        calculate_codon_counts("ATG", table=table)


def test_fasta_analysis(tmp_path):
    fasta_file = tmp_path / "genes.fasta"
    fasta_file.write_text(
        ">gene1\nATGGCTTAA\n>gene2\nATGATGTAG\n",
        encoding="utf-8",
    )

    results = analyze_codon_usage_fasta(fasta_file)

    assert len(results) == 2
    assert results[0]["sequence_id"] == "gene1"
    assert results[0]["stop_count"] == 1
    assert results[1]["sequence_id"] == "gene2"
    assert results[1]["codon_counts"]["ATG"] == 2


def test_fasta_analysis_supports_alternative_genetic_code(tmp_path):
    fasta_file = tmp_path / "genes.fasta"
    fasta_file.write_text(">gene1\nATGTGA\n", encoding="utf-8")

    results = analyze_codon_usage_fasta(fasta_file, table=2)

    assert results[0]["stop_count"] == 0


def test_empty_fasta_is_rejected(tmp_path):
    fasta_file = tmp_path / "empty.fasta"
    fasta_file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="No FASTA sequences"):
        analyze_codon_usage_fasta(fasta_file)


def test_rscu_values_sum_to_synonymous_group_size():
    rscu = calculate_rscu("GCTGCCGCA")

    alanine_rscu = sum(rscu[codon] for codon in ("GCT", "GCC", "GCA", "GCG"))

    assert alanine_rscu == pytest.approx(4.0)


def test_analysis_preserves_sequence_identifier():
    result = analyze_codon_usage("  gene  ", "ATG")
    assert result["sequence_id"] == "  gene  "
