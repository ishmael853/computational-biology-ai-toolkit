from pathlib import Path

import pytest
from Bio.Seq import Seq

from bio_toolkit.protein_motif_analyzer import (
    find_protein_motifs,
    find_protein_motifs_fasta,
)


def test_finds_exact_protein_motif():
    result = find_protein_motifs("protein001", "MALWMALW", "MALW")

    assert result["total_matches"] == 2
    assert [(m["start"], m["end"]) for m in result["matches"]] == [
        (1, 4),
        (5, 8),
    ]


def test_finds_overlapping_protein_motifs():
    result = find_protein_motifs("protein001", "AAAAA", "AAA")

    assert [(m["start"], m["end"]) for m in result["matches"]] == [
        (1, 3),
        (2, 4),
        (3, 5),
    ]


def test_finds_multiple_motifs():
    result = find_protein_motifs(
        "protein001",
        "MALWACDEFG",
        ["MAL", "ACD", "EFG"],
    )

    assert result["motif_counts"] == {"MAL": 1, "ACD": 1, "EFG": 1}
    assert result["total_matches"] == 3


def test_duplicate_motifs_are_removed():
    result = find_protein_motifs(
        "protein001",
        "MALWMALW",
        ["MALW", "MALW"],
    )

    assert result["motif_counts"] == {"MALW": 2}
    assert result["total_matches"] == 2


def test_no_motif_matches():
    result = find_protein_motifs("protein001", "AAAAAA", "CCC")

    assert result["total_matches"] == 0
    assert result["motif_counts"] == {"CCC": 0}
    assert result["matches"] == []


def test_motif_longer_than_sequence():
    result = find_protein_motifs("protein001", "MA", "MALW")

    assert result["total_matches"] == 0


def test_case_insensitive_input():
    result = find_protein_motifs("protein001", "malw", "MAL")

    assert result["total_matches"] == 1
    assert result["matches"][0]["matched_sequence"] == "MAL"


def test_accepts_biopython_sequence():
    result = find_protein_motifs("protein001", Seq("MALW"), "MAL")

    assert result["total_matches"] == 1


def test_accepts_all_standard_amino_acids():
    sequence = "ACDEFGHIKLMNPQRSTVWY"
    result = find_protein_motifs("protein001", sequence, sequence)

    assert result["total_matches"] == 1
    assert result["matches"][0]["matched_sequence"] == sequence


def test_match_coordinates_are_one_based_and_inclusive():
    result = find_protein_motifs("protein001", "ACDEFG", "DEF")

    assert result["matches"] == [
        {
            "motif": "DEF",
            "start": 3,
            "end": 5,
            "matched_sequence": "DEF",
        }
    ]


def test_matches_are_sorted_by_position():
    result = find_protein_motifs(
        "protein001",
        "ACDEFG",
        ["EF", "AC", "CD"],
    )

    assert [(match["motif"], match["start"]) for match in result["matches"]] == [
        ("AC", 1),
        ("CD", 2),
        ("EF", 4),
    ]


@pytest.mark.parametrize("sequence", ["", "   "])
def test_rejects_empty_sequence(sequence):
    with pytest.raises(ValueError, match="cannot be empty"):
        find_protein_motifs("protein001", sequence, "MAL")


def test_rejects_invalid_sequence_symbols():
    with pytest.raises(ValueError, match="Invalid amino acid characters"):
        find_protein_motifs("protein001", "MAL1", "MAL")


@pytest.mark.parametrize("sequence", ["MAL W", "MAL\nW"])
def test_rejects_internal_sequence_whitespace(sequence):
    with pytest.raises(ValueError, match="internal whitespace"):
        find_protein_motifs("protein001", sequence, "MAL")


@pytest.mark.parametrize("sequence", ["MAB", "MAJ", "MAX", "MAZ", "MAU", "MAO", "MA*"])
def test_rejects_ambiguous_and_stop_symbols(sequence):
    with pytest.raises(ValueError, match="Invalid amino acid characters"):
        find_protein_motifs("protein001", sequence, "MA")


def test_rejects_invalid_motif_symbols():
    with pytest.raises(ValueError, match="Invalid motif characters"):
        find_protein_motifs("protein001", "MALW", "MAX")


def test_rejects_empty_motif():
    with pytest.raises(ValueError, match="Motifs cannot be empty"):
        find_protein_motifs("protein001", "MALW", "")


def test_rejects_empty_motif_collection():
    with pytest.raises(ValueError, match="At least one motif"):
        find_protein_motifs("protein001", "MALW", [])


def test_rejects_invalid_sequence_type():
    with pytest.raises(TypeError, match="sequence must be"):
        find_protein_motifs("protein001", 123, "MAL")


def test_rejects_invalid_motif_type():
    with pytest.raises(TypeError, match="Every motif must be a string"):
        find_protein_motifs("protein001", "MALW", ["MAL", 123])


def test_rejects_invalid_motif_collection_type():
    with pytest.raises(TypeError, match="motifs must be"):
        find_protein_motifs("protein001", "MALW", 123)


def test_rejects_invalid_sequence_id():
    with pytest.raises(ValueError, match="sequence_id"):
        find_protein_motifs("", "MALW", "MAL")


def test_result_contains_sequence_metadata():
    result = find_protein_motifs("protein001", "MALWACD", "MAL")

    assert result["sequence_id"] == "protein001"
    assert result["length"] == 7
    assert result["total_matches"] == 1


def test_fasta_analysis(tmp_path: Path):
    fasta = tmp_path / "proteins.fasta"
    fasta.write_text(
        ">protein001\nMALWMALW\n>protein002\nAAAAAA\n",
        encoding="utf-8",
    )

    results = find_protein_motifs_fasta(fasta, ["MALW", "AAA"])

    assert len(results) == 2
    assert results[0]["sequence_id"] == "protein001"
    assert results[0]["motif_counts"] == {"MALW": 2, "AAA": 0}
    assert results[1]["motif_counts"] == {"MALW": 0, "AAA": 4}


def test_fasta_rejects_empty_file(tmp_path: Path):
    fasta = tmp_path / "empty.fasta"
    fasta.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="No FASTA sequences"):
        find_protein_motifs_fasta(fasta, "MAL")


def test_fasta_rejects_invalid_motif(tmp_path: Path):
    fasta = tmp_path / "valid.fasta"
    fasta.write_text(">protein001\nMALW\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid motif characters"):
        find_protein_motifs_fasta(fasta, "MAX")


def test_fasta_rejects_invalid_protein_sequence(tmp_path: Path):
    fasta = tmp_path / "invalid.fasta"
    fasta.write_text(">protein001\nMALX\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid amino acid characters"):
        find_protein_motifs_fasta(fasta, "MAL")
