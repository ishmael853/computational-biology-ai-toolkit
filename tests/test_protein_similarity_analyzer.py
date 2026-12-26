from pathlib import Path

import numpy as np
import pytest
from Bio.Seq import Seq

from bio_toolkit.protein_similarity_analyzer import (
    _build_aligned_sequences,
    align_protein_sequences,
    align_protein_sequences_fasta,
)


def test_global_alignment_returns_expected_result():
    result = align_protein_sequences(
        "protein001",
        "MALW",
        "protein002",
        "MAW",
    )

    assert result == {
        "sequence_id_1": "protein001",
        "sequence_id_2": "protein002",
        "mode": "global",
        "alignment_score": -4.0,
        "aligned_sequence_1": "MALW",
        "aligned_sequence_2": "MA-W",
        "alignment_length": 4,
        "identical_positions": 3,
        "percentage_identity": 100.0,
        "mismatch_count": 0,
        "gap_residue_count": 1,
        "gap_opening_count": 1,
    }


def test_local_alignment_identifies_shared_region():
    result = align_protein_sequences(
        "protein001",
        "AAMALWCC",
        "protein002",
        "MALW",
        mode="local",
    )

    assert result["aligned_sequence_1"] == "MALW"
    assert result["aligned_sequence_2"] == "MALW"
    assert result["alignment_score"] == 8.0
    assert result["percentage_identity"] == 100.0
    assert result["gap_residue_count"] == 0


def test_identical_sequences_have_full_identity():
    result = align_protein_sequences(
        "protein001",
        "ACDEFG",
        "protein002",
        "ACDEFG",
    )

    assert result["identical_positions"] == 6
    assert result["percentage_identity"] == 100.0
    assert result["mismatch_count"] == 0
    assert result["gap_residue_count"] == 0


def test_mismatches_are_counted_correctly():
    result = align_protein_sequences(
        "protein001",
        "ACD",
        "protein002",
        "AED",
    )

    assert result["identical_positions"] == 2
    assert result["mismatch_count"] == 1
    assert result["percentage_identity"] == 66.6667


def test_consecutive_gap_residues_count_as_one_gap_opening():
    result = align_protein_sequences(
        "protein001",
        "MALW",
        "protein002",
        "MW",
    )

    assert result["gap_residue_count"] == 2
    assert result["gap_opening_count"] == 1


def test_percentage_identity_excludes_gap_positions():
    result = align_protein_sequences(
        "protein001",
        "MALW",
        "protein002",
        "MAW",
    )

    assert result["identical_positions"] == 3
    assert result["gap_residue_count"] == 1
    assert result["percentage_identity"] == 100.0


def test_alignment_accepts_biopython_sequences():
    result = align_protein_sequences(
        "protein001",
        Seq("MALW"),
        "protein002",
        Seq("MALW"),
    )

    assert result["percentage_identity"] == 100.0


def test_alignment_normalizes_case_and_outer_whitespace():
    result = align_protein_sequences(
        "protein001",
        "  malw  ",
        "protein002",
        "MALW",
    )

    assert result["identical_positions"] == 4


def test_alignment_accepts_all_standard_amino_acids():
    sequence = "ACDEFGHIKLMNPQRSTVWY"

    result = align_protein_sequences(
        "protein001",
        sequence,
        "protein002",
        sequence,
    )

    assert result["identical_positions"] == 20


def test_custom_scoring_parameters_are_applied():
    result = align_protein_sequences(
        "protein001",
        "MALW",
        "protein002",
        "MALW",
        match_score=3.0,
        mismatch_score=-2.0,
        open_gap_score=-5.0,
        extend_gap_score=-1.0,
    )

    assert result["alignment_score"] == 12.0


@pytest.mark.parametrize("mode", ["invalid", "semi-global", "", None])
def test_rejects_invalid_alignment_mode(mode):
    with pytest.raises(ValueError, match="mode"):
        align_protein_sequences(
            "protein001",
            "MALW",
            "protein002",
            "MALW",
            mode=mode,
        )


@pytest.mark.parametrize(
    "sequence_id",
    ["", " ", None, 123],
)
def test_rejects_invalid_first_sequence_id(sequence_id):
    with pytest.raises(ValueError, match="sequence_id_1"):
        align_protein_sequences(
            sequence_id,
            "MALW",
            "protein002",
            "MALW",
        )


@pytest.mark.parametrize(
    "sequence_id",
    ["", " ", None, 123],
)
def test_rejects_invalid_second_sequence_id(sequence_id):
    with pytest.raises(ValueError, match="sequence_id_2"):
        align_protein_sequences(
            "protein001",
            "MALW",
            sequence_id,
            "MALW",
        )


@pytest.mark.parametrize(
    "sequence",
    ["", " ", None, 123],
)
def test_rejects_empty_or_invalid_first_sequence(sequence):
    expected_exception = (
        TypeError if sequence is None or isinstance(sequence, int) else ValueError
    )

    with pytest.raises(expected_exception):
        align_protein_sequences(
            "protein001",
            sequence,
            "protein002",
            "MALW",
        )


@pytest.mark.parametrize(
    "sequence",
    ["", " ", None, 123],
)
def test_rejects_empty_or_invalid_second_sequence(sequence):
    expected_exception = (
        TypeError if sequence is None or isinstance(sequence, int) else ValueError
    )

    with pytest.raises(expected_exception):
        align_protein_sequences(
            "protein001",
            "MALW",
            "protein002",
            sequence,
        )


@pytest.mark.parametrize(
    "sequence",
    ["MA LW", "MA\nLW", "MA\tLW"],
)
def test_rejects_internal_whitespace(sequence):
    with pytest.raises(ValueError, match="internal whitespace"):
        align_protein_sequences(
            "protein001",
            sequence,
            "protein002",
            "MALW",
        )


@pytest.mark.parametrize(
    "symbol",
    list("BJZXUO*"),
)
def test_rejects_ambiguous_and_stop_symbols(symbol):
    with pytest.raises(ValueError, match="standard amino acids only"):
        align_protein_sequences(
            "protein001",
            f"MA{symbol}",
            "protein002",
            "MALW",
        )


@pytest.mark.parametrize(
    "sequence",
    ["123", "MA-", "MA?"],
)
def test_rejects_invalid_sequence_characters(sequence):
    with pytest.raises(ValueError, match="standard amino acids only"):
        align_protein_sequences(
            "protein001",
            sequence,
            "protein002",
            "MALW",
        )


def test_local_alignment_with_no_positive_match():
    result = align_protein_sequences(
        "protein001",
        "AAAA",
        "protein002",
        "CCCC",
        mode="local",
    )

    assert result["aligned_sequence_1"] == ""
    assert result["aligned_sequence_2"] == ""
    assert result["percentage_identity"] == 0.0
    assert result["identical_positions"] == 0
    assert result["mismatch_count"] == 0
    assert result["gap_residue_count"] == 0
    assert result["gap_opening_count"] == 0


def test_fasta_analysis_returns_all_unique_pairs(tmp_path: Path):
    fasta = tmp_path / "proteins.fasta"
    fasta.write_text(
        ">protein001\nMALW\n>protein002\nMAW\n>protein003\nMALW\n",
        encoding="utf-8",
    )

    results = align_protein_sequences_fasta(fasta)

    assert len(results) == 3
    assert [
        (result["sequence_id_1"], result["sequence_id_2"]) for result in results
    ] == [
        ("protein001", "protein002"),
        ("protein001", "protein003"),
        ("protein002", "protein003"),
    ]


def test_fasta_analysis_supports_local_alignment(tmp_path: Path):
    fasta = tmp_path / "proteins.fasta"
    fasta.write_text(
        ">protein001\nAAMALWCC\n>protein002\nMALW\n",
        encoding="utf-8",
    )

    results = align_protein_sequences_fasta(fasta, mode="local")

    assert len(results) == 1
    assert results[0]["mode"] == "local"
    assert results[0]["percentage_identity"] == 100.0


def test_fasta_analysis_accepts_custom_scoring(tmp_path: Path):
    fasta = tmp_path / "proteins.fasta"
    fasta.write_text(
        ">protein001\nMALW\n>protein002\nMALW\n",
        encoding="utf-8",
    )

    results = align_protein_sequences_fasta(
        fasta,
        match_score=3.0,
        mismatch_score=-2.0,
        open_gap_score=-5.0,
        extend_gap_score=-1.0,
    )

    assert results[0]["alignment_score"] == 12.0


def test_fasta_rejects_empty_file(tmp_path: Path):
    fasta = tmp_path / "empty.fasta"
    fasta.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="At least two"):
        align_protein_sequences_fasta(fasta)


def test_fasta_rejects_single_sequence(tmp_path: Path):
    fasta = tmp_path / "single.fasta"
    fasta.write_text(">protein001\nMALW\n", encoding="utf-8")

    with pytest.raises(ValueError, match="At least two"):
        align_protein_sequences_fasta(fasta)


def test_fasta_rejects_invalid_protein_sequence(tmp_path: Path):
    fasta = tmp_path / "invalid.fasta"
    fasta.write_text(
        ">protein001\nMALW\n>protein002\nMALX\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="standard amino acids only"):
        align_protein_sequences_fasta(fasta)


def test_fasta_rejects_invalid_alignment_mode(tmp_path: Path):
    fasta = tmp_path / "proteins.fasta"
    fasta.write_text(
        ">protein001\nMALW\n>protein002\nMALW\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="mode"):
        align_protein_sequences_fasta(fasta, mode="invalid")


def test_build_aligned_sequences_rejects_unequal_diagonal_segments():
    class FakeAlignment:
        target = "AB"
        query = "XYZ"
        coordinates = np.array([[0, 2], [0, 3]])

    with pytest.raises(ValueError, match="Unsupported alignment coordinate"):
        _build_aligned_sequences(FakeAlignment())


def test_build_aligned_sequences_skips_zero_length_segments():
    class FakeAlignment:
        target = "ABC"
        query = "ABC"
        coordinates = np.array([[0, 1, 1, 3], [0, 1, 1, 3]])

    assert _build_aligned_sequences(FakeAlignment()) == ("ABC", "ABC")
