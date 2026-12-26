import pytest
from Bio.Seq import Seq

from bio_toolkit.protein_analyzer import (
    analyze_protein_fasta,
    analyze_protein_sequence,
    calculate_amino_acid_composition,
    calculate_amino_acid_frequencies,
    translate_dna_to_protein,
    translate_rna_to_protein,
)


@pytest.mark.parametrize(
    ("dna", "expected"),
    [
        ("ATGGCTTAA", "MA*"),
        ("ATGAAATAG", "MK*"),
        ("ATGAAATGA", "MK*"),
        ("ATGGCT", "MA"),
    ],
)
def test_dna_translation(dna, expected):
    assert translate_dna_to_protein(dna) == expected


def test_rna_translation():
    assert translate_rna_to_protein("AUGGCUUAA") == "MA*"


def test_translation_accepts_biopython_sequence():
    assert translate_dna_to_protein(Seq("ATGGCT")) == "MA"


def test_translation_stops_at_first_stop():
    assert translate_dna_to_protein("ATGTAAGCT", stop_at_first_stop=True) == "M"


def test_translation_preserves_stop_by_default():
    assert translate_dna_to_protein("ATGTAAGCT") == "M*A"


def test_translation_supports_alternative_genetic_code():
    # Vertebrate mitochondrial code: TGA encodes tryptophan.
    assert translate_dna_to_protein("ATGTGA", table=2) == "MW"


def test_translation_accepts_genetic_code_name():
    assert translate_dna_to_protein("ATGGCT", table="Standard") == "MA"


def test_basic_protein_analysis():
    result = analyze_protein_sequence("protein001", "MALW")
    assert result["sequence_id"] == "protein001"
    assert result["length"] == 4
    assert result["amino_acid_counts"]["M"] == 1
    assert result["amino_acid_counts"]["A"] == 1
    assert result["ambiguous_count"] == 0
    assert result["stop_count"] == 0


def test_protein_analysis_counts_ambiguous_residues():
    result = analyze_protein_sequence("protein002", "ABZXJUO")
    assert result["ambiguous_count"] == 6


def test_protein_analysis_counts_stop_symbols():
    result = analyze_protein_sequence("protein003", "MA*")
    assert result["stop_count"] == 1


def test_protein_composition():
    composition = calculate_amino_acid_composition("MAAM")
    assert composition["A"] == 2
    assert composition["M"] == 2
    assert composition["W"] == 0


def test_protein_frequencies():
    frequencies = calculate_amino_acid_frequencies("MAAM")
    assert frequencies["A"] == 50.0
    assert frequencies["M"] == 50.0


def test_protein_frequencies_include_ambiguous_symbols():
    frequencies = calculate_amino_acid_frequencies("AB")
    assert frequencies["A"] == 50.0
    assert frequencies["B"] == 50.0


def test_protein_frequencies_sum_to_100():
    assert sum(calculate_amino_acid_frequencies("MALWXB").values()) == pytest.approx(
        100.0, abs=0.03
    )


@pytest.mark.parametrize("symbol", list("ACDEFGHIKLMNPQRSTVWYBJZXUO*"))
def test_all_supported_protein_symbols_are_accepted(symbol):
    assert analyze_protein_sequence("protein004", symbol)["length"] == 1


def test_protein_analysis_accepts_biopython_sequence():
    result = analyze_protein_sequence("protein005", Seq("MALW"))
    assert result["length"] == 4


@pytest.mark.parametrize(
    "function",
    [translate_dna_to_protein, translate_rna_to_protein],
)
def test_translation_rejects_empty_sequences(function):
    with pytest.raises(ValueError, match="cannot be empty"):
        function("")


@pytest.mark.parametrize(
    ("function", "sequence"),
    [
        (translate_dna_to_protein, "ATGXAA"),
        (translate_rna_to_protein, "AUGXAA"),
    ],
)
def test_translation_rejects_invalid_nucleotides(function, sequence):
    with pytest.raises(ValueError, match="Invalid nucleotide characters"):
        function(sequence)


@pytest.mark.parametrize(
    ("function", "sequence"),
    [
        (translate_dna_to_protein, "ATGAA"),
        (translate_rna_to_protein, "AUGAA"),
    ],
)
def test_translation_rejects_incomplete_codons(function, sequence):
    with pytest.raises(ValueError, match="divisible by 3"):
        function(sequence)


def test_translation_rejects_internal_whitespace():
    with pytest.raises(ValueError, match="internal whitespace"):
        translate_dna_to_protein("ATG AAA")


def test_translation_rejects_invalid_type():
    with pytest.raises(TypeError):
        translate_dna_to_protein(123)


def test_translation_rejects_unknown_genetic_code():
    with pytest.raises(ValueError, match="Unknown genetic code table"):
        translate_dna_to_protein("ATG", table=999)


def test_translation_rejects_invalid_stop_option():
    with pytest.raises(TypeError, match="stop_at_first_stop"):
        translate_dna_to_protein("ATG", stop_at_first_stop=1)


@pytest.mark.parametrize("sequence", ["", "   "])
def test_protein_analysis_rejects_empty_sequences(sequence):
    with pytest.raises(ValueError, match="cannot be empty"):
        analyze_protein_sequence("protein006", sequence)


def test_protein_analysis_rejects_invalid_symbols():
    with pytest.raises(ValueError, match="Invalid amino acid characters"):
        analyze_protein_sequence("protein007", "MA1")


def test_protein_analysis_rejects_internal_whitespace():
    with pytest.raises(ValueError, match="internal whitespace"):
        analyze_protein_sequence("protein008", "MAL W")


def test_protein_analysis_rejects_invalid_sequence_id():
    with pytest.raises(ValueError, match="sequence_id"):
        analyze_protein_sequence("", "MALW")


def test_protein_analysis_rejects_invalid_type():
    with pytest.raises(TypeError):
        analyze_protein_sequence("protein009", 123)


def test_protein_fasta_analysis(tmp_path):
    fasta_file = tmp_path / "proteins.fasta"
    fasta_file.write_text(
        ">protein001\nMALW\n>protein002\nACDE\n",
        encoding="utf-8",
    )

    results = analyze_protein_fasta(fasta_file)

    assert len(results) == 2
    assert results[0]["sequence_id"] == "protein001"
    assert results[1]["sequence_id"] == "protein002"


def test_protein_fasta_rejects_empty_file(tmp_path):
    fasta_file = tmp_path / "empty.fasta"
    fasta_file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="No FASTA sequences"):
        analyze_protein_fasta(fasta_file)
