"""Protein secondary structure analysis using DSSP assignments."""

from pathlib import Path

from Bio import SeqIO
from Bio.Seq import Seq

VALID_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
AMBIGUOUS_AMINO_ACIDS = frozenset("BJZXUO")
VALID_PROTEIN_SYMBOLS = VALID_AMINO_ACIDS | AMBIGUOUS_AMINO_ACIDS | {"*"}

DSSP_ASSIGNMENT_GROUPS = {
    "H": "helix",
    "G": "helix",
    "I": "helix",
    "E": "sheet",
    "B": "sheet",
    "T": "coil",
    "S": "coil",
    "-": "coil",
    " ": "coil",
    "C": "coil",
}

STRUCTURE_CLASSES = ("helix", "sheet", "coil")


def _normalize_protein_sequence(sequence):
    """Validate and normalize a protein sequence."""
    if not isinstance(sequence, (str, Seq)):
        raise TypeError("sequence must be a string or Bio.Seq.Seq object.")

    normalized = str(sequence).upper().strip()

    if not normalized:
        raise ValueError("Protein sequence cannot be empty.")

    if any(character.isspace() for character in normalized):
        raise ValueError("Protein sequence cannot contain internal whitespace.")

    invalid = set(normalized) - VALID_PROTEIN_SYMBOLS
    if invalid:
        raise ValueError(f"Invalid amino acid characters: {', '.join(sorted(invalid))}")

    return normalized


def validate_protein_secondary_structure(sequence, assignments):
    """Validate DSSP assignments against a protein sequence."""
    normalized_sequence = _normalize_protein_sequence(sequence)

    if not isinstance(assignments, str):
        raise TypeError("assignments must be a string.")

    if len(assignments) != len(normalized_sequence):
        raise ValueError(
            "Secondary structure assignment length must match protein sequence length."
        )

    normalized_assignments = assignments.upper()
    invalid = set(normalized_assignments) - set(DSSP_ASSIGNMENT_GROUPS)

    if invalid:
        raise ValueError(
            f"Invalid DSSP assignment characters: {', '.join(sorted(invalid))}"
        )

    normalized_assignments = normalized_assignments.replace("C", "-")

    return normalized_sequence, normalized_assignments


def analyze_protein_secondary_structure(sequence_id, sequence, assignments):
    """Analyze residue-level DSSP assignments and structural composition."""
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise ValueError("sequence_id must be a non-empty string.")

    normalized_sequence, normalized_assignments = validate_protein_secondary_structure(
        sequence, assignments
    )

    residues = []
    counts = {structure: 0 for structure in STRUCTURE_CLASSES}

    for position, (amino_acid, assignment) in enumerate(
        zip(normalized_sequence, normalized_assignments, strict=True),
        start=1,
    ):
        structure = DSSP_ASSIGNMENT_GROUPS[assignment]
        counts[structure] += 1

        residues.append(
            {
                "position": position,
                "amino_acid": amino_acid,
                "assignment": assignment,
                "structure": structure,
            }
        )

    protein_length = len(normalized_sequence)
    percentages = {
        structure: round(count / protein_length * 100, 4)
        for structure, count in counts.items()
    }

    return {
        "sequence_id": sequence_id,
        "protein_length": protein_length,
        "residues": residues,
        "structure_counts": counts,
        "structure_percentages": percentages,
        "helix_count": counts["helix"],
        "sheet_count": counts["sheet"],
        "coil_count": counts["coil"],
        "helix_percentage": percentages["helix"],
        "sheet_percentage": percentages["sheet"],
        "coil_percentage": percentages["coil"],
    }


def analyze_protein_secondary_structure_fasta(fasta_path, assignments_by_id):
    """Analyze DSSP assignments for proteins in a FASTA file."""
    path = Path(fasta_path)

    if not path.is_file():
        raise FileNotFoundError(f"FASTA file not found: {path}")

    if not isinstance(assignments_by_id, dict):
        raise TypeError("assignments_by_id must be a dictionary.")

    if not assignments_by_id:
        raise ValueError("assignments_by_id cannot be empty.")

    for sequence_id, assignments in assignments_by_id.items():
        if not isinstance(sequence_id, str) or not sequence_id.strip():
            raise ValueError("Assignment sequence IDs must be non-empty strings.")
        if not isinstance(assignments, str):
            raise TypeError(f"Assignments for {sequence_id} must be a string.")

    records = {}
    for record in SeqIO.parse(path, "fasta"):
        sequence_id = record.id

        if not sequence_id:
            raise ValueError("FASTA contains a record with an empty sequence ID.")

        if sequence_id in records:
            raise ValueError(f"Duplicate FASTA sequence ID: {sequence_id}")

        records[sequence_id] = str(record.seq)

    if not records:
        raise ValueError("FASTA file contains no protein sequences.")

    fasta_ids = set(records)
    assignment_ids = set(assignments_by_id)

    missing_assignments = fasta_ids - assignment_ids
    if missing_assignments:
        raise ValueError(
            "Missing secondary structure assignments for FASTA IDs: "
            f"{', '.join(sorted(missing_assignments))}"
        )

    unknown_assignments = assignment_ids - fasta_ids
    if unknown_assignments:
        raise ValueError(
            "Assignments contain IDs absent from FASTA: "
            f"{', '.join(sorted(unknown_assignments))}"
        )

    return [
        analyze_protein_secondary_structure(
            sequence_id,
            sequence,
            assignments_by_id[sequence_id],
        )
        for sequence_id, sequence in records.items()
    ]
