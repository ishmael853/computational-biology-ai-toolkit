from pathlib import Path

import pytest
from Bio.Seq import Seq

from bio_toolkit.motif_analyzer import (
    find_motifs,
    find_motifs_fasta,
)


def test_finds_exact_motif():
    result = find_motifs("seq1", "ATGCGATG", "ATG", both_strands=False)
    assert result["total_matches"] == 2
    assert [(m["start"], m["end"]) for m in result["matches"]] == [
        (1, 3),
        (6, 8),
    ]


def test_finds_overlapping_motifs():
    result = find_motifs("seq1", "AAAAA", "AAA", both_strands=False)
    assert [(m["start"], m["end"]) for m in result["matches"]] == [
        (1, 3),
        (2, 4),
        (3, 5),
    ]


def test_finds_reverse_strand_motif():
    result = find_motifs("seq1", "TTTCAT", "ATG")
    reverse_matches = [m for m in result["matches"] if m["strand"] == "-"]
    assert len(reverse_matches) == 1
    assert reverse_matches[0]["start"] == 4
    assert reverse_matches[0]["end"] == 6
    assert reverse_matches[0]["matched_sequence"] == "ATG"


def test_reverse_strand_coordinates_refer_to_original_sequence():
    result = find_motifs("seq1", "CCCAT", "ATG")
    reverse_matches = [m for m in result["matches"] if m["strand"] == "-"]
    assert len(reverse_matches) == 1
    assert (reverse_matches[0]["start"], reverse_matches[0]["end"]) == (3, 5)


def test_iupac_motif_matches_multiple_sequences():
    result = find_motifs("seq1", "AAGACG", "ANG", both_strands=False)
    assert [(m["start"], m["matched_sequence"]) for m in result["matches"]] == [
        (1, "AAG"),
        (4, "ACG"),
    ]


def test_ambiguous_sequence_matches_compatible_motif():
    result = find_motifs("seq1", "AANG", "AARG", both_strands=False)
    assert result["total_matches"] == 1
    assert result["matches"][0]["matched_sequence"] == "AANG"


def test_multiple_motifs():
    result = find_motifs(
        "seq1",
        "ATGCCCTAA",
        ["ATG", "CCC", "TAA"],
        both_strands=False,
    )
    assert result["motif_counts"] == {"ATG": 1, "CCC": 1, "TAA": 1}
    assert result["total_matches"] == 3


def test_duplicate_motifs_are_removed():
    result = find_motifs("seq1", "ATGATG", ["ATG", "ATG"], False)
    assert result["motif_counts"] == {"ATG": 2}


def test_no_motif_matches():
    result = find_motifs("seq1", "AAAAAA", "CCC")
    assert result["total_matches"] == 0
    assert result["motif_counts"] == {"CCC": 0}
    assert result["matches"] == []


def test_motif_longer_than_sequence():
    result = find_motifs("seq1", "AT", "ATG")
    assert result["total_matches"] == 0


def test_case_insensitive_input():
    result = find_motifs("seq1", "atgc", "atg", False)
    assert result["total_matches"] == 1


def test_accepts_biopython_sequence():
    result = find_motifs("seq1", Seq("ATGC"), "ATG", False)
    assert result["total_matches"] == 1


def test_all_iupac_symbols_are_valid_motifs():
    result = find_motifs(
        "seq1",
        "ATGCRYSWKMBDHVN",
        "N",
        False,
    )
    assert result["total_matches"] == 15


@pytest.mark.parametrize("sequence", ["", "   "])
def test_rejects_empty_sequence(sequence):
    with pytest.raises(ValueError, match="cannot be empty"):
        find_motifs("seq1", sequence, "ATG")


def test_rejects_invalid_sequence():
    with pytest.raises(ValueError, match="Invalid DNA characters"):
        find_motifs("seq1", "ATGX", "ATG")


def test_rejects_invalid_motif():
    with pytest.raises(ValueError, match="Invalid motif characters"):
        find_motifs("seq1", "ATGC", "ATX")


def test_rejects_empty_motif():
    with pytest.raises(ValueError, match="Motifs cannot be empty"):
        find_motifs("seq1", "ATGC", "")


def test_rejects_empty_motif_collection():
    with pytest.raises(ValueError, match="At least one motif"):
        find_motifs("seq1", "ATGC", [])


def test_rejects_invalid_sequence_type():
    with pytest.raises(TypeError, match="sequence must be"):
        find_motifs("seq1", 123, "ATG")


def test_rejects_invalid_motif_type():
    with pytest.raises(TypeError, match="Every motif must be a string"):
        find_motifs("seq1", "ATGC", ["ATG", 123])


def test_rejects_invalid_sequence_id():
    with pytest.raises(ValueError, match="sequence_id"):
        find_motifs("", "ATGC", "ATG")


def test_rejects_non_boolean_strand_option():
    with pytest.raises(TypeError, match="both_strands"):
        find_motifs("seq1", "ATGC", "ATG", "yes")


def test_fasta_analysis(tmp_path: Path):
    fasta = tmp_path / "motifs.fasta"
    fasta.write_text(">seq1\nATGCCCATG\n>seq2\nAAATTT\n", encoding="utf-8")

    results = find_motifs_fasta(fasta, ["ATG", "CCC"], False)

    assert len(results) == 2
    assert results[0]["sequence_id"] == "seq1"
    assert results[0]["motif_counts"] == {"ATG": 2, "CCC": 1}
    assert results[1]["motif_counts"] == {"ATG": 0, "CCC": 0}


def test_fasta_rejects_empty_file(tmp_path: Path):
    fasta = tmp_path / "empty.fasta"
    fasta.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="No FASTA sequences"):
        find_motifs_fasta(fasta, "ATG")


def test_fasta_rejects_invalid_motif(tmp_path: Path):
    fasta = tmp_path / "valid.fasta"
    fasta.write_text(">seq1\nATGC\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid motif characters"):
        find_motifs_fasta(fasta, "ATX")


def test_fasta_uses_reverse_strand_by_default(tmp_path: Path):
    fasta = tmp_path / "reverse.fasta"
    fasta.write_text(">seq1\nTTTCAT\n", encoding="utf-8")

    results = find_motifs_fasta(fasta, "ATG")
    assert any(match["strand"] == "-" for match in results[0]["matches"])
