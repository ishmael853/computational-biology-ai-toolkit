from pathlib import Path

import pytest
from Bio.Seq import Seq

from bio_toolkit.alignment_analyzer import align_fasta, align_sequences


def test_identical_global_alignment():
    result = align_sequences("a", "ATGC", "b", "ATGC")
    assert result["score"] == 8
    assert result["percent_identity"] == 100.0
    assert result["percent_similarity"] == 100.0
    assert result["gap_columns"] == 0


def test_global_alignment_with_mismatch():
    result = align_sequences("a", "ATGC", "b", "ATCC")
    assert result["identical_positions"] == 3
    assert result["percent_identity"] == 75.0


def test_global_alignment_with_gap():
    result = align_sequences("a", "ACGT", "b", "AGT")
    assert result["gap_columns"] == 1
    assert result["gap_openings"] == 1
    assert result["aligned_length"] == len(result["aligned_sequence1"])
    assert len(result["aligned_sequence1"]) == len(result["aligned_sequence2"])


def test_local_alignment():
    result = align_sequences("a", "TTACGTAA", "b", "GGACGTCC", mode="local")
    assert result["mode"] == "local"
    assert result["percent_identity"] == 100.0
    assert result["aligned_length"] == 4
    assert result["score"] == 8


def test_iupac_compatible_symbols_are_similar():
    result = align_sequences("a", "AR", "b", "AG")
    assert result["identical_positions"] == 1
    assert result["similar_positions"] == 2
    assert result["percent_identity"] == 50.0
    assert result["percent_similarity"] == 100.0


def test_iupac_incompatible_symbols_are_not_similar():
    result = align_sequences("a", "AY", "b", "AG")
    assert result["identical_positions"] == 1
    assert result["similar_positions"] == 1
    assert result["percent_similarity"] == 50.0


def test_case_insensitive_sequences():
    result = align_sequences("a", "atgc", "b", "ATGC")
    assert result["percent_identity"] == 100.0


def test_accepts_biopython_sequences():
    result = align_sequences("a", Seq("ATGC"), "b", Seq("ATGC"))
    assert result["percent_identity"] == 100.0


def test_custom_alignment_scores():
    result = align_sequences("a", "ATGC", "b", "ATGC", match_score=3)
    assert result["score"] == 12


def test_custom_gap_penalties():
    result = align_sequences("a", "ACGT", "b", "AGT", gap_open=-5, gap_extend=-1)
    assert result["gap_columns"] == 1


def test_all_iupac_symbols_are_supported():
    sequence = "ACGTRYSWKMBDHVN"
    result = align_sequences("a", sequence, "b", sequence)
    assert result["percent_identity"] == 100.0
    assert result["percent_similarity"] == 100.0


def test_gap_statistics_without_gaps():
    result = align_sequences("a", "ATGC", "b", "ATGC")
    assert result["gap_columns"] == 0
    assert result["gap_openings"] == 0


@pytest.mark.parametrize("mode", ["invalid", "", None])
def test_rejects_invalid_alignment_mode(mode):
    with pytest.raises(ValueError, match="mode"):
        align_sequences("a", "ATGC", "b", "ATGC", mode=mode)


@pytest.mark.parametrize("sequence", ["", "   "])
def test_rejects_empty_sequence(sequence):
    with pytest.raises(ValueError, match="cannot be empty"):
        align_sequences("a", sequence, "b", "ATGC")


def test_rejects_invalid_sequence_characters():
    with pytest.raises(ValueError, match="Invalid sequence1 characters"):
        align_sequences("a", "ATGX", "b", "ATGC")


def test_rejects_invalid_sequence_type():
    with pytest.raises(TypeError, match="sequence1 must be"):
        align_sequences("a", 123, "b", "ATGC")


def test_rejects_empty_sequence_identifier():
    with pytest.raises(ValueError, match="sequence1_id"):
        align_sequences("", "ATGC", "b", "ATGC")


@pytest.mark.parametrize(
    ("parameter", "value", "error"),
    [
        ("match_score", 0, ValueError),
        ("mismatch_score", 1, ValueError),
        ("gap_open", 1, ValueError),
        ("gap_extend", 1, ValueError),
        ("match_score", float("inf"), ValueError),
        ("mismatch_score", float("nan"), ValueError),
        ("gap_open", True, TypeError),
        ("gap_extend", "invalid", TypeError),
    ],
)
def test_rejects_invalid_scoring_parameters(parameter, value, error):
    with pytest.raises(error):
        align_sequences("a", "ATGC", "b", "ATGC", **{parameter: value})


def test_fasta_pairwise_alignment(tmp_path: Path):
    fasta = tmp_path / "sequences.fasta"
    fasta.write_text(
        ">seq1\nATGC\n>seq2\nATGC\n>seq3\nATCC\n",
        encoding="utf-8",
    )

    results = align_fasta(fasta)

    assert len(results) == 3
    assert results[0]["sequence1_id"] == "seq1"
    assert results[0]["sequence2_id"] == "seq2"
    assert results[0]["percent_identity"] == 100.0


def test_fasta_supports_custom_mode(tmp_path: Path):
    fasta = tmp_path / "sequences.fasta"
    fasta.write_text(">seq1\nTTACGTAA\n>seq2\nGGACGTCC\n", encoding="utf-8")

    results = align_fasta(fasta, mode="local")

    assert len(results) == 1
    assert results[0]["mode"] == "local"
    assert results[0]["percent_identity"] == 100.0


def test_fasta_requires_two_sequences(tmp_path: Path):
    fasta = tmp_path / "single.fasta"
    fasta.write_text(">seq1\nATGC\n", encoding="utf-8")

    with pytest.raises(ValueError, match="at least two"):
        align_fasta(fasta)


def test_fasta_rejects_empty_file(tmp_path: Path):
    fasta = tmp_path / "empty.fasta"
    fasta.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="at least two"):
        align_fasta(fasta)
