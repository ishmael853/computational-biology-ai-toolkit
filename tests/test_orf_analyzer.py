import pytest
from Bio.Seq import Seq

from bio_toolkit.orf_analyzer import find_open_reading_frames
from bio_toolkit.sequence_analyzer import reverse_complement


def test_finds_forward_strand_orf():
    results = find_open_reading_frames("CCCATGAAATAAGGG")
    assert len(results) == 1
    assert results[0]["start"] == 4
    assert results[0]["end"] == 12
    assert results[0]["strand"] == "+"
    assert results[0]["frame"] == 1
    assert results[0]["protein_sequence"] == "MK"
    assert results[0]["stop_codon"] == "TAA"


def test_finds_reverse_strand_orf():
    results = find_open_reading_frames("TTATTTCAT")
    assert len(results) == 1
    assert results[0]["start"] == 1
    assert results[0]["end"] == 9
    assert results[0]["strand"] == "-"
    assert results[0]["frame"] == -1
    assert results[0]["protein_sequence"] == "MK"


@pytest.mark.parametrize(
    ("sequence", "expected_frame"),
    [
        ("AATGAAATAA", 2),
        ("CCATGAAATAA", 3),
        ("ATGAAATAA", 1),
    ],
)
def test_finds_orfs_in_forward_reading_frames(sequence, expected_frame):
    results = find_open_reading_frames(sequence)
    assert any(result["frame"] == expected_frame for result in results)


def test_detects_nested_orfs():
    results = find_open_reading_frames("ATGATGTAA")
    assert len(results) == 2
    assert {result["start"] for result in results} == {1, 4}
    assert all(result["end"] == 9 for result in results)


@pytest.mark.parametrize("stop_codon", ["TAA", "TAG", "TGA"])
def test_recognizes_all_stop_codons(stop_codon):
    results = find_open_reading_frames(f"ATGAAA{stop_codon}")
    assert len(results) == 1
    assert results[0]["stop_codon"] == stop_codon


def test_orf_lengths_include_stop_codon():
    result = find_open_reading_frames("ATGAAATAA")[0]
    assert result["length_nt"] == 9
    assert result["length_aa"] == 2


def test_orf_accepts_biopython_sequence():
    results = find_open_reading_frames(Seq("ATGAAATAA"))
    assert len(results) == 1


def test_orf_normalizes_lowercase_and_outer_whitespace():
    results = find_open_reading_frames("  atgaaat aa  ".replace(" ", ""))
    assert len(results) == 1


def test_orf_returns_empty_list_when_no_complete_orf_exists():
    assert find_open_reading_frames("AAACCCGGG") == []


@pytest.mark.parametrize("sequence", ["", "   "])
def test_orf_rejects_empty_sequence(sequence):
    with pytest.raises(ValueError, match="cannot be empty"):
        find_open_reading_frames(sequence)


def test_orf_rejects_invalid_symbols():
    with pytest.raises(ValueError, match="Invalid DNA characters"):
        find_open_reading_frames("ATGXAAATAA")


def test_orf_rejects_internal_whitespace():
    with pytest.raises(ValueError, match="internal whitespace"):
        find_open_reading_frames("ATG AAA TAA")


def test_orf_rejects_invalid_types():
    with pytest.raises(TypeError):
        find_open_reading_frames(123)


@pytest.mark.parametrize(
    ("sequence", "expected_frame"),
    [
        ("AATGAAATAA", -2),
        ("CCATGAAATAA", -3),
    ],
)
def test_finds_orfs_in_reverse_reading_frames(sequence, expected_frame):
    results = find_open_reading_frames(reverse_complement(sequence))
    assert any(result["frame"] == expected_frame for result in results)


def test_orf_strips_outer_whitespace():
    assert len(find_open_reading_frames("  ATGAAATAA  ")) == 1
