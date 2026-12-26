from pathlib import Path

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqUtils.ProtParam import ProteinAnalysis

VALID_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


def _normalize_sequence(sequence):
    if not isinstance(sequence, (str, Seq)):
        raise TypeError("sequence must be a string or Bio.Seq.Seq object.")

    normalized = str(sequence).upper().strip()

    if not normalized:
        raise ValueError("Protein sequence cannot be empty.")

    if any(character.isspace() for character in normalized):
        raise ValueError("Protein sequence cannot contain internal whitespace.")

    invalid = set(normalized) - VALID_AMINO_ACIDS
    if invalid:
        raise ValueError(
            f"Physicochemical analysis requires standard amino acids only: "
            f"{', '.join(sorted(invalid))}"
        )

    return normalized


def analyze_protein_properties(sequence_id, sequence):
    """Calculate sequence-based physicochemical properties of a protein."""
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise ValueError("sequence_id must be a non-empty string.")

    normalized = _normalize_sequence(sequence)
    analysis = ProteinAnalysis(normalized)
    extinction_reduced, extinction_oxidized = analysis.molar_extinction_coefficient()

    return {
        "sequence_id": sequence_id,
        "length": len(normalized),
        "molecular_weight_da": round(analysis.molecular_weight(), 4),
        "theoretical_pi": round(analysis.isoelectric_point(), 4),
        "gravy": round(analysis.gravy(), 4),
        "aromaticity": round(analysis.aromaticity(), 4),
        "instability_index": round(analysis.instability_index(), 4),
        "molar_extinction_coefficient_reduced": extinction_reduced,
        "molar_extinction_coefficient_oxidized": extinction_oxidized,
    }


def analyze_protein_properties_fasta(file_path):
    """Calculate physicochemical properties for every FASTA protein."""
    results = []

    for record in SeqIO.parse(Path(file_path), "fasta"):
        results.append(analyze_protein_properties(record.id, record.seq))

    if not results:
        raise ValueError("No FASTA sequences found.")

    return results
