from pathlib import Path
from types import SimpleNamespace

import pytest
from Bio.Seq import Seq

from bio_toolkit.protein_secondary_structure import (
    DSSP_ASSIGNMENT_GROUPS,
    analyze_protein_secondary_structure,
    analyze_protein_secondary_structure_fasta,
    validate_protein_secondary_structure,
)


@pytest.mark.parametrize(
    ("assignment", "expected"),
    [
        ("H", "helix"),
        ("G", "helix"),
        ("I", "helix"),
        ("E", "sheet"),
        ("B", "sheet"),
        ("T", "coil"),
        ("S", "coil"),
        ("-", "coil"),
        (" ", "coil"),
        ("C", "coil"),
    ],
)
def test_dssp_assignment_groups(assignment, expected):
    assert DSSP_ASSIGNMENT_GROUPS[assignment] == expected


def test_validate_accepts_string_sequence():
    assert validate_protein_secondary_structure("acde", "HEC-") == (
        "ACDE",
        "HE--",
    )


def test_validate_accepts_biopython_sequence():
    assert validate_protein_secondary_structure(Seq("acde"), "HGIE") == (
        "ACDE",
        "HGIE",
    )


def test_validate_normalizes_lowercase_assignments():
    assert validate_protein_secondary_structure("ACDE", "hgie") == (
        "ACDE",
        "HGIE",
    )


def test_validate_preserves_blank_coil_assignments():
    assert validate_protein_secondary_structure("ACDE", "H E-") == (
        "ACDE",
        "H E-",
    )


@pytest.mark.parametrize("sequence", [None, 123, ["A"]])
def test_validate_rejects_unsupported_sequence_types(sequence):
    with pytest.raises(TypeError, match="sequence must be"):
        validate_protein_secondary_structure(sequence, "H")


@pytest.mark.parametrize("sequence", ["", "   ", Seq("")])
def test_validate_rejects_empty_sequences(sequence):
    with pytest.raises(ValueError, match="cannot be empty"):
        validate_protein_secondary_structure(sequence, "")


def test_validate_rejects_internal_sequence_whitespace():
    with pytest.raises(ValueError, match="internal whitespace"):
        validate_protein_secondary_structure("AC DE", "HHHHH")


def test_validate_rejects_invalid_amino_acids():
    with pytest.raises(ValueError, match="Invalid amino acid"):
        validate_protein_secondary_structure("ACD?", "HHHH")


@pytest.mark.parametrize("assignments", [None, 123, ["H"]])
def test_validate_rejects_non_string_assignments(assignments):
    with pytest.raises(TypeError, match="assignments must be a string"):
        validate_protein_secondary_structure("A", assignments)


@pytest.mark.parametrize(
    ("sequence", "assignments"),
    [("ACD", "HH"), ("A", "HH")],
)
def test_validate_rejects_assignment_length_mismatch(sequence, assignments):
    with pytest.raises(ValueError, match="length must match"):
        validate_protein_secondary_structure(sequence, assignments)


def test_validate_rejects_invalid_dssp_codes():
    with pytest.raises(ValueError, match="Invalid DSSP assignment"):
        validate_protein_secondary_structure("ACD", "HXE")


def test_analyze_returns_residue_level_assignments():
    result = analyze_protein_secondary_structure(
        "protein001",
        "ACDEFGHI",
        "HGIEBTS-",
    )

    assert result["sequence_id"] == "protein001"
    assert result["protein_length"] == 8
    assert result["residues"] == [
        {
            "position": 1,
            "amino_acid": "A",
            "assignment": "H",
            "structure": "helix",
        },
        {
            "position": 2,
            "amino_acid": "C",
            "assignment": "G",
            "structure": "helix",
        },
        {
            "position": 3,
            "amino_acid": "D",
            "assignment": "I",
            "structure": "helix",
        },
        {
            "position": 4,
            "amino_acid": "E",
            "assignment": "E",
            "structure": "sheet",
        },
        {
            "position": 5,
            "amino_acid": "F",
            "assignment": "B",
            "structure": "sheet",
        },
        {
            "position": 6,
            "amino_acid": "G",
            "assignment": "T",
            "structure": "coil",
        },
        {
            "position": 7,
            "amino_acid": "H",
            "assignment": "S",
            "structure": "coil",
        },
        {
            "position": 8,
            "amino_acid": "I",
            "assignment": "-",
            "structure": "coil",
        },
    ]


def test_analyze_calculates_structural_counts_and_percentages():
    result = analyze_protein_secondary_structure(
        "protein001",
        "ACDEFGHI",
        "HGIEBTS-",
    )

    assert result["structure_counts"] == {
        "helix": 3,
        "sheet": 2,
        "coil": 3,
    }
    assert result["structure_percentages"] == {
        "helix": 37.5,
        "sheet": 25.0,
        "coil": 37.5,
    }
    assert result["helix_count"] == 3
    assert result["sheet_count"] == 2
    assert result["coil_count"] == 3
    assert result["helix_percentage"] == 37.5
    assert result["sheet_percentage"] == 25.0
    assert result["coil_percentage"] == 37.5


def test_analyze_normalizes_coil_shorthand():
    result = analyze_protein_secondary_structure("protein001", "AC", "HC")

    assert result["residues"][1]["assignment"] == "-"
    assert result["residues"][1]["structure"] == "coil"
    assert result["coil_count"] == 1


def test_analyze_handles_all_helix():
    result = analyze_protein_secondary_structure("protein001", "AAAA", "HHHH")

    assert result["structure_counts"] == {
        "helix": 4,
        "sheet": 0,
        "coil": 0,
    }
    assert result["structure_percentages"] == {
        "helix": 100.0,
        "sheet": 0.0,
        "coil": 0.0,
    }


def test_analyze_handles_all_sheet():
    result = analyze_protein_secondary_structure("protein001", "AAAA", "EEEE")

    assert result["structure_counts"] == {
        "helix": 0,
        "sheet": 4,
        "coil": 0,
    }


def test_analyze_handles_all_coil():
    result = analyze_protein_secondary_structure("protein001", "AAAA", "----")

    assert result["structure_counts"] == {
        "helix": 0,
        "sheet": 0,
        "coil": 4,
    }


def test_analyze_accepts_ambiguous_and_stop_symbols():
    result = analyze_protein_secondary_structure("protein001", "ABZX*", "HGE-T")

    assert result["protein_length"] == 5
    assert result["structure_counts"] == {
        "helix": 2,
        "sheet": 1,
        "coil": 2,
    }


@pytest.mark.parametrize("sequence_id", ["", "   ", None, 123])
def test_analyze_rejects_invalid_sequence_ids(sequence_id):
    with pytest.raises(ValueError, match="sequence_id must be"):
        analyze_protein_secondary_structure(sequence_id, "A", "H")


def test_fasta_analysis_returns_results_in_fasta_order(tmp_path):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(
        ">protein002 description\nACDE\n>protein001\nFGHI\n",
        encoding="utf-8",
    )

    results = analyze_protein_secondary_structure_fasta(
        fasta_path,
        {
            "protein001": "EEEE",
            "protein002": "HHHH",
        },
    )

    assert [result["sequence_id"] for result in results] == [
        "protein002",
        "protein001",
    ]
    assert results[0]["helix_count"] == 4
    assert results[1]["sheet_count"] == 4


def test_fasta_analysis_accepts_path_objects(tmp_path):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(">protein001\nACDE\n", encoding="utf-8")

    results = analyze_protein_secondary_structure_fasta(
        Path(fasta_path),
        {"protein001": "HHHH"},
    )

    assert len(results) == 1
    assert results[0]["protein_length"] == 4


def test_fasta_analysis_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="FASTA file not found"):
        analyze_protein_secondary_structure_fasta(
            tmp_path / "missing.fasta",
            {"protein001": "HHHH"},
        )


@pytest.mark.parametrize("assignments", [None, [], "invalid"])
def test_fasta_analysis_rejects_non_dictionary_assignments(
    tmp_path,
    assignments,
):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(">protein001\nACDE\n", encoding="utf-8")

    with pytest.raises(TypeError, match="assignments_by_id must be a dictionary"):
        analyze_protein_secondary_structure_fasta(fasta_path, assignments)


def test_fasta_analysis_rejects_empty_assignment_dictionary(tmp_path):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(">protein001\nACDE\n", encoding="utf-8")

    with pytest.raises(ValueError, match="cannot be empty"):
        analyze_protein_secondary_structure_fasta(fasta_path, {})


@pytest.mark.parametrize("sequence_id", ["", "   ", None, 123])
def test_fasta_analysis_rejects_invalid_assignment_ids(
    tmp_path,
    sequence_id,
):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(">protein001\nACDE\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Assignment sequence IDs"):
        analyze_protein_secondary_structure_fasta(
            fasta_path,
            {sequence_id: "HHHH"},
        )


def test_fasta_analysis_rejects_non_string_assignment_values(tmp_path):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(">protein001\nACDE\n", encoding="utf-8")

    with pytest.raises(TypeError, match="Assignments for protein001"):
        analyze_protein_secondary_structure_fasta(
            fasta_path,
            {"protein001": None},
        )


def test_fasta_analysis_rejects_empty_fasta(tmp_path):
    fasta_path = tmp_path / "empty.fasta"
    fasta_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="contains no protein sequences"):
        analyze_protein_secondary_structure_fasta(
            fasta_path,
            {"protein001": "HHHH"},
        )


def test_fasta_analysis_rejects_duplicate_fasta_ids(tmp_path, monkeypatch):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(">protein001\nACDE\n", encoding="utf-8")

    records = [
        SimpleNamespace(id="protein001", seq="ACDE"),
        SimpleNamespace(id="protein001", seq="FGHI"),
    ]
    monkeypatch.setattr(
        "bio_toolkit.protein_secondary_structure.SeqIO.parse",
        lambda *_args: iter(records),
    )

    with pytest.raises(ValueError, match="Duplicate FASTA sequence ID"):
        analyze_protein_secondary_structure_fasta(
            fasta_path,
            {"protein001": "HHHH"},
        )


def test_fasta_analysis_rejects_empty_fasta_record_id(tmp_path, monkeypatch):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(">protein001\nACDE\n", encoding="utf-8")

    monkeypatch.setattr(
        "bio_toolkit.protein_secondary_structure.SeqIO.parse",
        lambda *_args: iter([SimpleNamespace(id="", seq="ACDE")]),
    )

    with pytest.raises(ValueError, match="empty sequence ID"):
        analyze_protein_secondary_structure_fasta(
            fasta_path,
            {"protein001": "HHHH"},
        )


def test_fasta_analysis_rejects_missing_assignments(tmp_path):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(
        ">protein001\nACDE\n>protein002\nFGHI\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing secondary structure assignments"):
        analyze_protein_secondary_structure_fasta(
            fasta_path,
            {"protein001": "HHHH"},
        )


def test_fasta_analysis_rejects_unknown_assignment_ids(tmp_path):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(">protein001\nACDE\n", encoding="utf-8")

    with pytest.raises(ValueError, match="IDs absent from FASTA"):
        analyze_protein_secondary_structure_fasta(
            fasta_path,
            {
                "protein001": "HHHH",
                "protein999": "EEEE",
            },
        )


def test_fasta_analysis_propagates_invalid_sequence_errors(tmp_path):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(">protein001\nACD?\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid amino acid"):
        analyze_protein_secondary_structure_fasta(
            fasta_path,
            {"protein001": "HHHH"},
        )


def test_fasta_analysis_propagates_assignment_length_errors(tmp_path):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(">protein001\nACDE\n", encoding="utf-8")

    with pytest.raises(ValueError, match="length must match"):
        analyze_protein_secondary_structure_fasta(
            fasta_path,
            {"protein001": "HHH"},
        )
