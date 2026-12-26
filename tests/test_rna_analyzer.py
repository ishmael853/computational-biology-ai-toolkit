import pytest
from Bio.Seq import Seq

from bio_toolkit.rna_analyzer import (
    analyze_rna_fasta,
    analyze_rna_sequence,
    calculate_rna_composition,
    calculate_rna_frequencies,
    transcribe_dna_to_rna,
)


def test_basic_rna_analysis():
    result = analyze_rna_sequence("rna001", "AUGCCG")
    assert result["length"] == 6
    assert result["A"] == 1
    assert result["U"] == 1
    assert result["G"] == 2
    assert result["C"] == 2
    assert result["GC_content"] == 66.67


def test_rna_analysis_accepts_biopython_sequence():
    result = analyze_rna_sequence("rna002", Seq("AUGC"))
    assert result["length"] == 4


@pytest.mark.parametrize("symbol", list("ACGURY S W K M B D H V N".replace(" ", "")))
def test_all_rna_iupac_symbols_are_accepted(symbol):
    result = analyze_rna_sequence("rna003", symbol)
    assert result["length"] == 1


@pytest.mark.parametrize(
    ("sequence", "expected"),
    [
        ("AAAA", 0.0),
        ("CCCC", 100.0),
        ("GGGG", 100.0),
        ("UUUU", 0.0),
        ("NNNN", 50.0),
        ("SSSS", 100.0),
        ("WWWW", 0.0),
        ("AUGC", 50.0),
    ],
)
def test_rna_gc_content(sequence, expected):
    assert analyze_rna_sequence("rna004", sequence)["GC_content"] == expected


def test_rna_ambiguous_count():
    result = analyze_rna_sequence("rna005", "AUGNRY")
    assert result["ambiguous_count"] == 3


def test_rna_composition_with_ambiguity():
    assert calculate_rna_composition("AR") == {
        "A": 1.5,
        "U": 0.0,
        "G": 0.5,
        "C": 0.0,
    }


def test_rna_frequencies_with_ambiguity():
    assert calculate_rna_frequencies("AR") == {
        "A": 75.0,
        "U": 0.0,
        "G": 25.0,
        "C": 0.0,
    }


def test_rna_frequencies_sum_to_100():
    assert sum(calculate_rna_frequencies("AUGCRYN").values()) == pytest.approx(100.0)


def test_rna_composition_accepts_biopython_sequence():
    assert calculate_rna_composition(Seq("AUGC")) == {
        "A": 1.0,
        "U": 1.0,
        "G": 1.0,
        "C": 1.0,
    }


@pytest.mark.parametrize(
    ("dna", "rna"),
    [
        ("ATGC", "AUGC"),
        ("atgc", "AUGC"),
        ("ATGCRYSWKMBDHVN", "AUGCRYSWKMBDHVN"),
    ],
)
def test_dna_to_rna_transcription(dna, rna):
    assert transcribe_dna_to_rna(dna) == rna


def test_transcription_accepts_biopython_sequence():
    assert transcribe_dna_to_rna(Seq("ATGC")) == "AUGC"


@pytest.mark.parametrize(
    "function",
    [
        lambda value: analyze_rna_sequence("rna006", value),
        calculate_rna_composition,
        calculate_rna_frequencies,
        transcribe_dna_to_rna,
    ],
)
def test_rna_functions_reject_empty_sequences(function):
    with pytest.raises(ValueError):
        function("")


@pytest.mark.parametrize(
    "function",
    [
        lambda value: analyze_rna_sequence("rna007", value),
        calculate_rna_composition,
        calculate_rna_frequencies,
        transcribe_dna_to_rna,
    ],
)
def test_rna_functions_reject_invalid_symbols(function):
    with pytest.raises(ValueError):
        function("AUGX")


@pytest.mark.parametrize(
    "function",
    [
        lambda value: analyze_rna_sequence("rna008", value),
        calculate_rna_composition,
        calculate_rna_frequencies,
        transcribe_dna_to_rna,
    ],
)
def test_rna_functions_reject_invalid_types(function):
    with pytest.raises(TypeError):
        function(123)


@pytest.mark.parametrize("sequence_id", [None, 123, "", "   "])
def test_rna_analysis_rejects_invalid_sequence_ids(sequence_id):
    with pytest.raises(ValueError):
        analyze_rna_sequence(sequence_id, "AUGC")


def test_rna_analysis_rejects_internal_whitespace():
    with pytest.raises(ValueError):
        analyze_rna_sequence("rna009", "AU GC")


def test_rna_fasta_analysis(tmp_path):
    fasta_file = tmp_path / "rna.fasta"
    fasta_file.write_text(">rna1\nAUGC\n>rna2\nGGUU\n", encoding="utf-8")

    results = analyze_rna_fasta(fasta_file)

    assert len(results) == 2
    assert results[0]["sequence_id"] == "rna1"
    assert results[1]["GC_content"] == 50.0


def test_rna_fasta_analysis_rejects_empty_file(tmp_path):
    fasta_file = tmp_path / "empty.fasta"
    fasta_file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="No FASTA sequences found"):
        analyze_rna_fasta(fasta_file)


def test_rna_analysis_normalizes_lowercase_sequence():
    result = analyze_rna_sequence("rna010", "augc")
    assert result["A"] == 1
    assert result["U"] == 1
    assert result["GC_content"] == 50.0


def test_rna_analysis_strips_outer_whitespace():
    result = analyze_rna_sequence("rna011", "  AUGC  ")
    assert result["length"] == 4
