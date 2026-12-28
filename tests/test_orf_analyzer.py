"""Tests for six-frame open reading frame analysis."""

from pathlib import Path

import pytest
from Bio.Seq import Seq

from bio_toolkit.orf_analyzer import (
    analyze_orfs,
    analyze_orfs_fasta,
    find_open_reading_frames,
)


def test_detects_forward_orf_with_expected_coordinates_and_translation() -> None:
    result = analyze_orfs("forward", "ATGGCTTAA")

    assert result["orf_count"] == 1
    orf = result["orfs"][0]
    assert (orf["start"], orf["end"]) == (0, 9)
    assert orf["strand"] == "+"
    assert orf["frame"] == 1
    assert orf["start_codon"] == "ATG"
    assert orf["stop_codon"] == "TAA"
    assert orf["nucleotide_sequence"] == "ATGGCTTAA"
    assert orf["protein_sequence"] == "MA"
    assert orf["length"] == 9
    assert orf["protein_length"] == 2


def test_detects_reverse_strand_orf_with_original_sequence_coordinates() -> None:
    result = analyze_orfs("reverse", "TTAAGCCAT")

    reverse_orfs = [orf for orf in result["orfs"] if orf["strand"] == "-"]
    assert len(reverse_orfs) == 1
    orf = reverse_orfs[0]
    assert (orf["start"], orf["end"]) == (0, 9)
    assert orf["frame"] == -1
    assert orf["nucleotide_sequence"] == "ATGGCTTAA"
    assert orf["protein_sequence"] == "MA"


@pytest.mark.parametrize(
    ("sequence", "expected_frame"),
    [
        ("AATGGCTTAA", 2),
        ("AAATGGCTTAA", 3),
    ],
)
def test_detects_orfs_in_offset_reading_frames(
    sequence: str, expected_frame: int
) -> None:
    result = analyze_orfs("offset", sequence)
    assert any(
        orf["strand"] == "+" and orf["frame"] == expected_frame
        for orf in result["orfs"]
    )


def test_retains_nested_orfs() -> None:
    result = analyze_orfs("nested", "ATGATGGCTTAA")

    assert result["orf_count"] == 2
    assert {orf["start"] for orf in result["orfs"]} == {0, 3}


def test_translates_ambiguous_internal_codon_as_x() -> None:
    result = analyze_orfs("ambiguous", "ATGNNNGCTTAA")

    assert result["orf_count"] == 1
    assert result["orfs"][0]["protein_sequence"] == "MXA"


def test_minimum_orf_length_filters_by_amino_acid_residues() -> None:
    assert find_open_reading_frames("ATGGCTTAA", min_orf_length=2)
    assert find_open_reading_frames("ATGGCTTAA", min_orf_length=3) == []


def test_accepts_biopython_sequence() -> None:
    result = analyze_orfs("biopython", Seq("ATGGCTTAA"))
    assert result["orf_count"] == 1
    assert result["orfs"][0]["protein_sequence"] == "MA"


def test_uses_selected_genetic_code_start_codons() -> None:
    standard = analyze_orfs("standard", "ATAGCTTAA", table=1)
    mitochondrial = analyze_orfs("mitochondrial", "ATAGCTTAA", table=2)

    assert standard["orf_count"] == 0
    assert mitochondrial["orf_count"] == 1
    assert mitochondrial["orfs"][0]["protein_sequence"] == "MA"
    assert mitochondrial["genetic_code"] == 2


def test_returns_empty_result_when_no_complete_orf_exists() -> None:
    result = analyze_orfs("none", "CCCCCCCCCC")

    assert result["orf_count"] == 0
    assert result["orfs"] == []


@pytest.mark.parametrize("sequence", ["", "   "])
def test_rejects_empty_sequence(sequence: str) -> None:
    with pytest.raises(ValueError):
        find_open_reading_frames(sequence)


@pytest.mark.parametrize("sequence", ["ATGZAA", "ATG-AAA", "ATG123"])
def test_rejects_invalid_dna_characters(sequence: str) -> None:
    with pytest.raises(ValueError):
        find_open_reading_frames(sequence)


def test_rejects_non_sequence_input() -> None:
    with pytest.raises(TypeError):
        find_open_reading_frames(123)  # type: ignore[arg-type]


@pytest.mark.parametrize("minimum", [0, -1])
def test_rejects_nonpositive_minimum_orf_length(minimum: int) -> None:
    with pytest.raises(ValueError):
        find_open_reading_frames("ATGGCTTAA", min_orf_length=minimum)


@pytest.mark.parametrize("minimum", [True, 1.5, "2"])
def test_rejects_non_integer_minimum_orf_length(minimum: object) -> None:
    with pytest.raises(TypeError):
        find_open_reading_frames(
            "ATGGCTTAA",
            min_orf_length=minimum,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("table", [0, 999, "not-a-genetic-code"])
def test_rejects_unknown_genetic_code(table: int | str) -> None:
    with pytest.raises((ValueError, KeyError)):
        find_open_reading_frames("ATGGCTTAA", table=table)


def test_rejects_empty_sequence_identifier() -> None:
    with pytest.raises(ValueError):
        analyze_orfs(" ", "ATGGCTTAA")


def test_fasta_analysis_processes_multiple_records(tmp_path: Path) -> None:
    fasta = tmp_path / "orfs.fasta"
    fasta.write_text(
        ">gene_one\nATGGCTTAA\n>gene_two\nATGAAATAA\n",
        encoding="utf-8",
    )

    results = analyze_orfs_fasta(fasta)

    assert len(results) == 2
    assert [result["sequence_id"] for result in results] == [
        "gene_one",
        "gene_two",
    ]
    assert [result["orf_count"] for result in results] == [1, 1]


def test_fasta_analysis_rejects_file_without_records(tmp_path: Path) -> None:
    fasta = tmp_path / "empty.fasta"
    fasta.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="No FASTA sequences found"):
        analyze_orfs_fasta(fasta)
