from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from Bio import SeqIO
from Bio.Seq import Seq

VALID_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")


def _normalize_protein_sequence(sequence: str | Seq) -> str:
    """Validate and normalize a standard amino acid sequence."""
    if not isinstance(sequence, (str, Seq)):
        raise TypeError("sequence must be a string or Bio.Seq.Seq object.")

    normalized = str(sequence).upper().strip()

    if not normalized:
        raise ValueError("Protein sequence cannot be empty.")

    if any(character.isspace() for character in normalized):
        raise ValueError("Protein sequence cannot contain internal whitespace.")

    invalid = set(normalized) - VALID_AMINO_ACIDS
    if invalid:
        raise ValueError(f"Invalid amino acid characters: {', '.join(sorted(invalid))}")

    return normalized


def _normalize_motifs(motifs: str | Iterable[str]) -> list[str]:
    """Validate and normalize one or more exact protein motifs."""
    if isinstance(motifs, str):
        values = [motifs]
    elif isinstance(motifs, Iterable):
        values = list(motifs)
    else:
        raise TypeError("motifs must be a string or an iterable of strings.")

    if not values:
        raise ValueError("At least one motif must be provided.")

    normalized = []

    for motif in values:
        if not isinstance(motif, str):
            raise TypeError("Every motif must be a string.")

        motif = motif.upper().strip()

        if not motif:
            raise ValueError("Motifs cannot be empty.")

        invalid = set(motif) - VALID_AMINO_ACIDS
        if invalid:
            raise ValueError(f"Invalid motif characters: {', '.join(sorted(invalid))}")

        if motif not in normalized:
            normalized.append(motif)

    return normalized


def find_protein_motifs(
    sequence_id: str,
    sequence: str | Seq,
    motifs: str | Iterable[str],
) -> dict:
    """
    Find exact protein motifs, including overlapping occurrences.

    Coordinates are 1-based and inclusive.
    Only the 20 standard amino acids are accepted.
    """
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise ValueError("sequence_id must be a non-empty string.")

    normalized_sequence = _normalize_protein_sequence(sequence)
    normalized_motifs = _normalize_motifs(motifs)
    sequence_length = len(normalized_sequence)

    matches = []

    for motif in normalized_motifs:
        motif_length = len(motif)

        for position in range(sequence_length - motif_length + 1):
            matched_sequence = normalized_sequence[position : position + motif_length]

            if matched_sequence != motif:
                continue

            matches.append(
                {
                    "motif": motif,
                    "start": position + 1,
                    "end": position + motif_length,
                    "matched_sequence": matched_sequence,
                }
            )

    matches.sort(key=lambda item: (item["start"], item["end"], item["motif"]))

    motif_counts = dict(Counter(match["motif"] for match in matches))

    for motif in normalized_motifs:
        motif_counts.setdefault(motif, 0)

    return {
        "sequence_id": sequence_id,
        "length": sequence_length,
        "total_matches": len(matches),
        "motif_counts": motif_counts,
        "matches": matches,
    }


def find_protein_motifs_fasta(
    file_path: str | Path,
    motifs: str | Iterable[str],
) -> list[dict]:
    """Find exact protein motifs in every sequence in a FASTA file."""
    normalized_motifs = _normalize_motifs(motifs)
    results = []

    for record in SeqIO.parse(file_path, "fasta"):
        results.append(
            find_protein_motifs(
                record.id,
                record.seq,
                normalized_motifs,
            )
        )

    if not results:
        raise ValueError("No FASTA sequences found.")

    return results
