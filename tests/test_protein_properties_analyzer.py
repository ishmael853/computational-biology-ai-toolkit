from pathlib import Path

import pytest
from Bio.Seq import Seq

from bio_toolkit.protein_properties_analyzer import (
    analyze_protein_properties,
    analyze_protein_properties_fasta,
)

REFERENCE_SEQUENCE = "ACDEFGHIKLMNPQRSTVWY"


def test_analyze_protein_properties_returns_expected_values():
    result = analyze_protein_properties("protein001", REFERENCE_SEQUENCE)

    assert result == {
        "sequence_id": "protein001",
        "length": 20,
        "molecular_weight_da": 2395.7134,
        "theoretical_pi": 6.7846,
        "gravy": -0.49,
        "aromaticity": 0.15,
        "instability_index": 84.74,
        "molar_extinction_coefficient_reduced": 6990,
        "molar_extinction_coefficient_oxidized": 6990,
    }


def test_analysis_accepts_biopython_sequence():
    result = analyze_protein_properties("protein002", Seq("MALW"))

    assert result["sequence_id"] == "protein002"
    assert result["length"] == 4


def test_analysis_normalizes_case_and_outer_whitespace():
    result = analyze_protein_properties("protein003", "  malw  ")

    assert result["length"] == 4
    assert result["molecular_weight_da"] > 0


@pytest.mark.parametrize("sequence_id", ["", " ", None, 123])
def test_analysis_rejects_invalid_sequence_id(sequence_id):
    with pytest.raises(ValueError, match="sequence_id"):
        analyze_protein_properties(sequence_id, "MALW")


@pytest.mark.parametrize("sequence", ["", " ", None, 123])
def test_analysis_rejects_empty_or_invalid_sequence(sequence):
    expected_exception = (
        TypeError if sequence is None or isinstance(sequence, int) else ValueError
    )

    with pytest.raises(expected_exception):
        analyze_protein_properties("protein004", sequence)


@pytest.mark.parametrize("sequence", ["MA LW", "MA\nLW", "MA\tLW"])
def test_analysis_rejects_internal_whitespace(sequence):
    with pytest.raises(ValueError, match="internal whitespace"):
        analyze_protein_properties("protein005", sequence)


@pytest.mark.parametrize("symbol", list("BJZXUO*"))
def test_analysis_rejects_ambiguous_and_stop_symbols(symbol):
    with pytest.raises(ValueError, match="standard amino acids only"):
        analyze_protein_properties("protein006", f"MA{symbol}")


@pytest.mark.parametrize("sequence", ["123", "MA-", "MA?"])
def test_analysis_rejects_invalid_characters(sequence):
    with pytest.raises(ValueError, match="standard amino acids only"):
        analyze_protein_properties("protein007", sequence)


def test_single_amino_acid_properties_are_calculated():
    result = analyze_protein_properties("protein008", "W")

    assert result["length"] == 1
    assert result["aromaticity"] == 1.0
    assert result["gravy"] == pytest.approx(-0.9)


def test_extinction_coefficients_distinguish_cysteine_assumptions():
    result = analyze_protein_properties("protein009", "WWCC")

    assert result["molar_extinction_coefficient_reduced"] == 11000
    assert result["molar_extinction_coefficient_oxidized"] == 11125


def test_fasta_analysis_returns_properties_for_each_record(tmp_path):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(">protein001\nMALW\n>protein002\nACDE\n")

    results = analyze_protein_properties_fasta(fasta_path)

    assert len(results) == 2
    assert results[0]["sequence_id"] == "protein001"
    assert results[0]["length"] == 4
    assert results[1]["sequence_id"] == "protein002"
    assert results[1]["length"] == 4


def test_fasta_analysis_rejects_empty_file(tmp_path):
    fasta_path = tmp_path / "empty.fasta"
    fasta_path.write_text("")

    with pytest.raises(ValueError, match="No FASTA sequences found"):
        analyze_protein_properties_fasta(fasta_path)


def test_fasta_analysis_rejects_file_without_records(tmp_path):
    fasta_path = tmp_path / "invalid.fasta"
    fasta_path.write_text("This is not a FASTA record.")

    with pytest.raises(ValueError):
        analyze_protein_properties_fasta(fasta_path)


def test_fasta_analysis_accepts_path_object(tmp_path):
    fasta_path = Path(tmp_path) / "single.fasta"
    fasta_path.write_text(">protein003\nMALW\n")

    result = analyze_protein_properties_fasta(fasta_path)

    assert result[0]["sequence_id"] == "protein003"
