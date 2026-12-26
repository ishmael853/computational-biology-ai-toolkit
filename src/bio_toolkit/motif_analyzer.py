from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from Bio import SeqIO
from Bio.Seq import Seq

IUPAC_BASES = {
    "A": frozenset("A"),
    "C": frozenset("C"),
    "G": frozenset("G"),
    "T": frozenset("T"),
    "R": frozenset("AG"),
    "Y": frozenset("CT"),
    "S": frozenset("GC"),
    "W": frozenset("AT"),
    "K": frozenset("GT"),
    "M": frozenset("AC"),
    "B": frozenset("CGT"),
    "D": frozenset("AGT"),
    "H": frozenset("ACT"),
    "V": frozenset("ACG"),
    "N": frozenset("ACGT"),
}

COMPLEMENT = str.maketrans(
    "ACGTRYSWKMBDHVN",
    "TGCAYRSWMKVHDBN",
)


def _normalize_sequence(sequence: str | Seq) -> str:
    """Validate and normalize a DNA sequence."""
    if not isinstance(sequence, (str, Seq)):
        raise TypeError("sequence must be a string or Bio.Seq.Seq object.")

    normalized = str(sequence).upper().strip()

    if not normalized:
        raise ValueError("DNA sequence cannot be empty.")

    invalid = set(normalized) - IUPAC_BASES.keys()
    if invalid:
        raise ValueError(f"Invalid DNA characters: {', '.join(sorted(invalid))}")

    return normalized


def _normalize_motifs(motifs: str | Iterable[str]) -> list[str]:
    """Validate and normalize one or more IUPAC DNA motifs."""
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

        invalid = set(motif) - IUPAC_BASES.keys()
        if invalid:
            raise ValueError(f"Invalid motif characters: {', '.join(sorted(invalid))}")

        if motif not in normalized:
            normalized.append(motif)

    return normalized


def _matches_at(sequence: str, motif: str, position: int) -> bool:
    """Check whether a motif is compatible with a sequence at a position."""
    for offset, symbol in enumerate(motif):
        if not (IUPAC_BASES[sequence[position + offset]] & IUPAC_BASES[symbol]):
            return False

    return True


def _search_strand(
    sequence: str,
    motif: str,
    strand: str,
    sequence_length: int,
) -> list[dict]:
    """Find overlapping motif occurrences on one strand."""
    matches = []
    motif_length = len(motif)

    for position in range(sequence_length - motif_length + 1):
        if not _matches_at(sequence, motif, position):
            continue

        if strand == "+":
            start = position + 1
            end = position + motif_length
            matched_sequence = sequence[position : position + motif_length]
        else:
            start = sequence_length - position - motif_length + 1
            end = sequence_length - position
            matched_sequence = sequence[position : position + motif_length]

        matches.append(
            {
                "motif": motif,
                "start": start,
                "end": end,
                "strand": strand,
                "matched_sequence": matched_sequence,
            }
        )

    return matches


def find_motifs(
    sequence_id: str,
    sequence: str | Seq,
    motifs: str | Iterable[str],
    both_strands: bool = True,
) -> dict:
    """
    Find exact or IUPAC-compatible DNA motifs.

    Coordinates are 1-based and inclusive on the original sequence.
    Overlapping occurrences are included. Reverse-strand matched sequences
    are reported in reverse-complement orientation.
    """
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise ValueError("sequence_id must be a non-empty string.")

    if not isinstance(both_strands, bool):
        raise TypeError("both_strands must be a boolean.")

    normalized_sequence = _normalize_sequence(sequence)
    normalized_motifs = _normalize_motifs(motifs)
    sequence_length = len(normalized_sequence)

    matches = []

    for motif in normalized_motifs:
        if len(motif) > sequence_length:
            continue

        matches.extend(
            _search_strand(
                normalized_sequence,
                motif,
                "+",
                sequence_length,
            )
        )

        if both_strands:
            reverse_sequence = normalized_sequence.translate(COMPLEMENT)[::-1]
            matches.extend(
                _search_strand(
                    reverse_sequence,
                    motif,
                    "-",
                    sequence_length,
                )
            )

    matches.sort(
        key=lambda item: (item["start"], item["end"], item["motif"], item["strand"])
    )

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


def find_motifs_fasta(
    file_path: str | Path,
    motifs: str | Iterable[str],
    both_strands: bool = True,
) -> list[dict]:
    """Find motifs in every DNA sequence in a FASTA file."""
    normalized_motifs = _normalize_motifs(motifs)
    results = []

    for record in SeqIO.parse(file_path, "fasta"):
        results.append(
            find_motifs(
                record.id,
                record.seq,
                normalized_motifs,
                both_strands,
            )
        )

    if not results:
        raise ValueError("No FASTA sequences found.")

    return results
