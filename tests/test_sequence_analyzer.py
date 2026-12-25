import pytest
from Bio.Seq import Seq
from bio_toolkit.sequence_analyzer import analyze_sequence


def test_sequence_length():
    result = analyze_sequence("test_001", "ATGC")
    assert result["length"] == 4


def test_gc_content():
    result = analyze_sequence("test_002", "GGCCAT")
    assert result["GC_content"] == 66.67


def test_invalid_sequence():
    with pytest.raises(ValueError):
        analyze_sequence("test_003", "ATGX")


def test_empty_sequence():
    with pytest.raises(ValueError):
        analyze_sequence("test_004", "")


def test_ambiguous_nucleotide_n():
    result = analyze_sequence("test_n", "ATGCN")
    assert result["GC_content"] == 50.0
    assert result["ambiguous_count"] == 1


def test_ambiguity_symbol_s():
    result = analyze_sequence("test_s", "SSSS")
    assert result["GC_content"] == 100.0


def test_ambiguity_symbol_w():
    result = analyze_sequence("test_w", "WWWW")
    assert result["GC_content"] == 0.0


def test_ambiguity_symbol_b():
    result = analyze_sequence("test_b", "BBBB")
    assert result["GC_content"] == 66.67


def test_ambiguity_symbol_d():
    result = analyze_sequence("test_d", "DDDD")
    assert result["GC_content"] == 33.33


def test_lowercase_ambiguous_sequence():
    result = analyze_sequence("test_lower", "atgcn")
    assert result["GC_content"] == 50.0


def test_invalid_iupac_symbol():
    import pytest

    with pytest.raises(ValueError):
        analyze_sequence("test_invalid", "ATGCX")


def test_ambiguous_sequence_count():
    result = analyze_sequence("test_count", "ATGCRYN")
    assert result["ambiguous_count"] == 3


@pytest.mark.parametrize(
    ("symbol", "expected_gc"),
    [
        ("R", 50.0),
        ("Y", 50.0),
        ("S", 100.0),
        ("W", 0.0),
        ("K", 50.0),
        ("M", 50.0),
        ("B", 66.67),
        ("D", 33.33),
        ("H", 33.33),
        ("V", 66.67),
        ("N", 50.0),
    ],
)
def test_all_iupac_ambiguity_codes(symbol, expected_gc):
    result = analyze_sequence("iupac_test", symbol)
    assert result["GC_content"] == expected_gc
    assert result["ambiguous_count"] == 1


def test_whitespace_only_sequence():
    with pytest.raises(ValueError, match="cannot be empty"):
        analyze_sequence("test_whitespace", "   ")


def test_internal_whitespace_is_rejected():
    with pytest.raises(ValueError, match="Invalid DNA characters"):
        analyze_sequence("test_internal_space", "AT GC")


@pytest.mark.parametrize("sequence", [None, 123, ["A", "T", "G", "C"]])
def test_non_string_sequence_is_rejected(sequence):
    with pytest.raises(TypeError, match="sequence must be"):
        analyze_sequence("test_invalid_type", sequence)


@pytest.mark.parametrize("sequence_id", [None, 123, "", "   "])
def test_invalid_sequence_id_is_rejected(sequence_id):
    with pytest.raises(ValueError, match="sequence_id must be a non-empty string"):
        analyze_sequence(sequence_id, "ATGC")

from bio_toolkit.sequence_analyzer import (
    calculate_nucleotide_composition,
    calculate_nucleotide_frequencies,
    reverse_complement,
)


def test_nucleotide_composition():
    result = calculate_nucleotide_composition("AAGGTTCC")
    assert result == {"A": 2.0, "T": 2.0, "G": 2.0, "C": 2.0}


def test_nucleotide_composition_with_ambiguity():
    result = calculate_nucleotide_composition("AR")
    assert result == {"A": 1.5, "T": 0.0, "G": 0.5, "C": 0.0}


def test_nucleotide_frequencies():
    result = calculate_nucleotide_frequencies("AAGGTTCC")
    assert result == {"A": 25.0, "T": 25.0, "G": 25.0, "C": 25.0}


def test_nucleotide_frequencies_with_ambiguity():
    result = calculate_nucleotide_frequencies("AR")
    assert result == {"A": 75.0, "T": 0.0, "G": 25.0, "C": 0.0}


def test_nucleotide_frequencies_sum_to_100():
    result = calculate_nucleotide_frequencies("ATGCRYN")
    assert sum(result.values()) == pytest.approx(100.0)


def test_reverse_complement():
    assert reverse_complement("ATGC") == "GCAT"


@pytest.mark.parametrize(
    ("sequence", "expected"),
    [
        ("R", "Y"),
        ("Y", "R"),
        ("S", "S"),
        ("W", "W"),
        ("K", "M"),
        ("M", "K"),
        ("B", "V"),
        ("D", "H"),
        ("H", "D"),
        ("V", "B"),
        ("N", "N"),
    ],
)
def test_iupac_reverse_complement(sequence, expected):
    assert reverse_complement(sequence) == expected


def test_reverse_complement_lowercase():
    assert reverse_complement("atgc") == "GCAT"


def test_reverse_complement_is_involutive():
    sequence = "ATGCRYSWKMBDHVN"
    assert reverse_complement(reverse_complement(sequence)) == sequence


@pytest.mark.parametrize(
    "function",
    [
        calculate_nucleotide_composition,
        calculate_nucleotide_frequencies,
        reverse_complement,
    ],
)
def test_new_analysis_functions_reject_empty_sequences(function):
    with pytest.raises(ValueError, match="cannot be empty"):
        function("")


@pytest.mark.parametrize(
    "function",
    [
        calculate_nucleotide_composition,
        calculate_nucleotide_frequencies,
        reverse_complement,
    ],
)
def test_new_analysis_functions_reject_invalid_symbols(function):
    with pytest.raises(ValueError, match="Invalid DNA characters"):
        function("ATGX")


@pytest.mark.parametrize(
    "function",
    [
        calculate_nucleotide_composition,
        calculate_nucleotide_frequencies,
        reverse_complement,
    ],
)
def test_new_analysis_functions_reject_invalid_types(function):
    with pytest.raises(TypeError, match="sequence must be"):
        function(123)


def test_nucleotide_composition_accepts_biopython_seq():
    result = calculate_nucleotide_composition(Seq("ATGC"))
    assert result == {"A": 1.0, "T": 1.0, "G": 1.0, "C": 1.0}


def test_reverse_complement_accepts_biopython_seq():
    assert reverse_complement(Seq("ATGC")) == "GCAT"
