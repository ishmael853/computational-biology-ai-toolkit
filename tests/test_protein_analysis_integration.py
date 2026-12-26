import math

import pytest

from bio_toolkit.protein_analyzer import analyze_protein_fasta
from bio_toolkit.protein_motif_analyzer import find_protein_motifs_fasta
from bio_toolkit.protein_properties_analyzer import analyze_protein_properties_fasta
from bio_toolkit.protein_secondary_structure import (
    analyze_protein_secondary_structure_fasta,
)
from bio_toolkit.protein_similarity_analyzer import align_protein_sequences_fasta


def test_protein_analysis_pipeline(tmp_path):
    sequences = {
        "protein_1": "MKWVTFISLLFLFSSAYS",
        "protein_2": "MKWVTFISLLFLFSSAYA",
    }
    fasta = tmp_path / "integration.fasta"
    fasta.write_text(
        "".join(f">{name}\n{sequence}\n" for name, sequence in sequences.items()),
        encoding="utf-8",
    )

    protein_results = analyze_protein_fasta(fasta)
    property_results = analyze_protein_properties_fasta(fasta)
    motif_results = find_protein_motifs_fasta(fasta, ["MKW", "FIS", "SS"])
    similarity_results = align_protein_sequences_fasta(fasta)
    structure_results = analyze_protein_secondary_structure_fasta(
        fasta,
        {name: "H" * len(sequence) for name, sequence in sequences.items()},
    )

    assert [result["sequence_id"] for result in protein_results] == list(sequences)
    assert all(result["length"] == 18 for result in protein_results)
    assert all(
        sum(result["amino_acid_counts"].values()) == result["length"]
        for result in protein_results
    )
    assert [result["ambiguous_count"] for result in protein_results] == [0, 0]

    assert all(result["length"] == 18 for result in property_results)
    assert all(
        math.isfinite(result["molecular_weight_da"])
        and math.isfinite(result["theoretical_pi"])
        and math.isfinite(result["gravy"])
        for result in property_results
    )
    assert (
        property_results[0]["molecular_weight_da"]
        > property_results[1]["molecular_weight_da"]
    )

    assert [result["total_matches"] for result in motif_results] == [3, 3]
    assert motif_results[0]["matches"] == [
        {"motif": "MKW", "start": 1, "end": 3, "matched_sequence": "MKW"},
        {"motif": "FIS", "start": 6, "end": 8, "matched_sequence": "FIS"},
        {"motif": "SS", "start": 14, "end": 15, "matched_sequence": "SS"},
    ]

    assert len(similarity_results) == 1
    alignment = similarity_results[0]
    assert alignment["alignment_length"] == 18
    assert alignment["identical_positions"] == 17
    assert alignment["mismatch_count"] == 1
    assert alignment["gap_residue_count"] == 0
    assert alignment["percentage_identity"] == pytest.approx(94.4444, abs=0.0001)

    assert len(structure_results) == 2
    for result in structure_results:
        assert result["protein_length"] == 18
        assert result["structure_counts"] == {
            "helix": 18,
            "sheet": 0,
            "coil": 0,
        }
        assert sum(result["structure_counts"].values()) == result["protein_length"]
        assert result["helix_percentage"] == 100.0
