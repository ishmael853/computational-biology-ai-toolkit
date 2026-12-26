from itertools import combinations
from math import isfinite
from pathlib import Path

from Bio import Align, SeqIO
from Bio.Align.substitution_matrices import Array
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


def _normalize_sequence(sequence: str | Seq, name: str) -> str:
    """Validate and normalize a DNA sequence."""
    if not isinstance(sequence, (str, Seq)):
        raise TypeError(f"{name} must be a string or Bio.Seq.Seq object.")

    normalized = str(sequence).upper().strip()

    if not normalized:
        raise ValueError(f"{name} cannot be empty.")

    invalid = set(normalized) - IUPAC_BASES.keys()
    if invalid:
        raise ValueError(f"Invalid {name} characters: {', '.join(sorted(invalid))}")

    return normalized


def _validate_score(value: int | float, name: str) -> float:
    """Validate a finite numeric alignment score."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number.")

    if not isfinite(value):
        raise ValueError(f"{name} must be finite.")

    return float(value)


def _build_substitution_matrix(
    match_score: float,
    mismatch_score: float,
) -> Array:
    """Build an IUPAC-aware nucleotide substitution matrix."""
    alphabet = "".join(IUPAC_BASES)
    matrix = Array(alphabet=alphabet, dims=2)

    for first in alphabet:
        for second in alphabet:
            matrix[first, second] = (
                match_score
                if IUPAC_BASES[first] & IUPAC_BASES[second]
                else mismatch_score
            )

    return matrix


def _alignment_statistics(
    aligned_first: str,
    aligned_second: str,
) -> dict:
    """Calculate identity, similarity, and gap statistics."""
    aligned_length = len(aligned_first)

    if aligned_length != len(aligned_second):
        raise ValueError("Aligned sequences must have equal lengths.")

    paired_columns = 0
    exact_matches = 0
    compatible_matches = 0
    gap_columns = 0
    gap_openings = 0
    previous_gap = False

    for first, second in zip(aligned_first, aligned_second):
        has_gap = first == "-" or second == "-"

        if has_gap:
            gap_columns += 1

            if not previous_gap:
                gap_openings += 1

            previous_gap = True
            continue

        previous_gap = False
        paired_columns += 1

        if first == second:
            exact_matches += 1

        if IUPAC_BASES[first] & IUPAC_BASES[second]:
            compatible_matches += 1

    identity = exact_matches / paired_columns * 100 if paired_columns else 0.0
    similarity = compatible_matches / paired_columns * 100 if paired_columns else 0.0

    return {
        "aligned_length": aligned_length,
        "paired_columns": paired_columns,
        "identical_positions": exact_matches,
        "similar_positions": compatible_matches,
        "percent_identity": round(identity, 2),
        "percent_similarity": round(similarity, 2),
        "gap_columns": gap_columns,
        "gap_openings": gap_openings,
    }


def align_sequences(
    sequence1_id: str,
    sequence1: str | Seq,
    sequence2_id: str,
    sequence2: str | Seq,
    mode: str = "global",
    match_score: int | float = 2,
    mismatch_score: int | float = -1,
    gap_open: int | float = -2,
    gap_extend: int | float = -0.5,
) -> dict:
    """
    Perform global or local pairwise DNA sequence alignment.

    Identity measures exact symbol matches among non-gap aligned columns.
    Similarity additionally counts compatible IUPAC nucleotide symbols.
    """
    for name, value in (
        ("sequence1_id", sequence1_id),
        ("sequence2_id", sequence2_id),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string.")

    if mode not in ("global", "local"):
        raise ValueError("mode must be 'global' or 'local'.")

    first = _normalize_sequence(sequence1, "sequence1")
    second = _normalize_sequence(sequence2, "sequence2")

    match_score = _validate_score(match_score, "match_score")
    mismatch_score = _validate_score(mismatch_score, "mismatch_score")
    gap_open = _validate_score(gap_open, "gap_open")
    gap_extend = _validate_score(gap_extend, "gap_extend")

    if match_score <= 0:
        raise ValueError("match_score must be positive.")

    if mismatch_score > 0:
        raise ValueError("mismatch_score must not be positive.")

    if gap_open > 0 or gap_extend > 0:
        raise ValueError("Gap penalties must not be positive.")

    aligner = Align.PairwiseAligner()
    aligner.mode = mode
    aligner.substitution_matrix = _build_substitution_matrix(
        match_score,
        mismatch_score,
    )
    aligner.open_gap_score = gap_open
    aligner.extend_gap_score = gap_extend

    alignment = aligner.align(first, second)[0]
    aligned_first = str(alignment[0])
    aligned_second = str(alignment[1])

    statistics = _alignment_statistics(aligned_first, aligned_second)

    return {
        "sequence1_id": sequence1_id,
        "sequence2_id": sequence2_id,
        "mode": mode,
        "score": float(alignment.score),
        "aligned_sequence1": aligned_first,
        "aligned_sequence2": aligned_second,
        **statistics,
    }


def align_fasta(
    file_path: str | Path,
    mode: str = "global",
    match_score: int | float = 2,
    mismatch_score: int | float = -1,
    gap_open: int | float = -2,
    gap_extend: int | float = -0.5,
) -> list[dict]:
    """Align every unique pair of sequences in a FASTA file."""
    records = list(SeqIO.parse(file_path, "fasta"))

    if len(records) < 2:
        raise ValueError("FASTA file must contain at least two sequences.")

    return [
        align_sequences(
            first.id,
            first.seq,
            second.id,
            second.seq,
            mode,
            match_score,
            mismatch_score,
            gap_open,
            gap_extend,
        )
        for first, second in combinations(records, 2)
    ]
