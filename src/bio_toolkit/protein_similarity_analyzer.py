from itertools import combinations
from pathlib import Path

from Bio import SeqIO
from Bio.Align import PairwiseAligner
from Bio.Seq import Seq

VALID_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")


def _normalize_sequence(sequence: str | Seq) -> str:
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
        raise ValueError(
            "Protein alignment requires standard amino acids only: "
            f"{', '.join(sorted(invalid))}"
        )

    return normalized


def _validate_sequence_id(sequence_id: str, parameter_name: str) -> None:
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise ValueError(f"{parameter_name} must be a non-empty string.")


def _build_aligned_sequences(alignment) -> tuple[str, str]:
    """Reconstruct aligned sequences from Biopython alignment coordinates."""
    target = alignment.target
    query = alignment.query
    coordinates = alignment.coordinates

    aligned_target = []
    aligned_query = []

    for index in range(coordinates.shape[1] - 1):
        target_start, target_end = coordinates[0, index : index + 2]
        query_start, query_end = coordinates[1, index : index + 2]

        target_start = int(target_start)
        target_end = int(target_end)
        query_start = int(query_start)
        query_end = int(query_end)

        target_length = target_end - target_start
        query_length = query_end - query_start

        if target_length and query_length:
            if target_length != query_length:
                raise ValueError("Unsupported alignment coordinate segment.")

            aligned_target.append(target[target_start:target_end])
            aligned_query.append(query[query_start:query_end])

        elif target_length:
            aligned_target.append(target[target_start:target_end])
            aligned_query.append("-" * target_length)

        elif query_length:
            aligned_target.append("-" * query_length)
            aligned_query.append(query[query_start:query_end])

    return "".join(aligned_target), "".join(aligned_query)


def _calculate_alignment_statistics(
    aligned_target: str,
    aligned_query: str,
) -> dict:
    """Calculate identity, mismatch, and gap statistics."""
    identical_positions = 0
    mismatch_count = 0
    gap_residue_count = 0
    gap_opening_count = 0
    aligned_residue_pairs = 0
    previous_gap = None

    for target_residue, query_residue in zip(
        aligned_target,
        aligned_query,
        strict=True,
    ):
        if target_residue == "-" or query_residue == "-":
            gap_residue_count += 1

            current_gap = "target" if target_residue == "-" else "query"

            if current_gap != previous_gap:
                gap_opening_count += 1

            previous_gap = current_gap
            continue

        previous_gap = None
        aligned_residue_pairs += 1

        if target_residue == query_residue:
            identical_positions += 1
        else:
            mismatch_count += 1

    percentage_identity = (
        identical_positions / aligned_residue_pairs * 100
        if aligned_residue_pairs
        else 0.0
    )

    return {
        "alignment_length": len(aligned_target),
        "identical_positions": identical_positions,
        "percentage_identity": round(percentage_identity, 4),
        "mismatch_count": mismatch_count,
        "gap_residue_count": gap_residue_count,
        "gap_opening_count": gap_opening_count,
    }


def align_protein_sequences(
    sequence_id_1: str,
    sequence_1: str | Seq,
    sequence_id_2: str,
    sequence_2: str | Seq,
    mode: str = "global",
    match_score: float = 2.0,
    mismatch_score: float = -1.0,
    open_gap_score: float = -10.0,
    extend_gap_score: float = -0.5,
) -> dict:
    """
    Align two protein sequences using global or local alignment.

    Global alignment uses the Needleman-Wunsch algorithm.
    Local alignment uses the Smith-Waterman algorithm.

    Percentage identity excludes alignment columns containing gaps.
    """
    _validate_sequence_id(sequence_id_1, "sequence_id_1")
    _validate_sequence_id(sequence_id_2, "sequence_id_2")

    if mode not in {"global", "local"}:
        raise ValueError("mode must be either 'global' or 'local'.")

    normalized_1 = _normalize_sequence(sequence_1)
    normalized_2 = _normalize_sequence(sequence_2)

    aligner = PairwiseAligner()
    aligner.mode = mode
    aligner.match_score = match_score
    aligner.mismatch_score = mismatch_score
    aligner.open_gap_score = open_gap_score
    aligner.extend_gap_score = extend_gap_score

    alignments = aligner.align(normalized_1, normalized_2)

    if len(alignments) == 0:
        alignment_score = 0.0
        aligned_sequence_1 = ""
        aligned_sequence_2 = ""
    else:
        alignment = alignments[0]
        alignment_score = float(alignment.score)
        aligned_sequence_1, aligned_sequence_2 = _build_aligned_sequences(alignment)

    statistics = _calculate_alignment_statistics(
        aligned_sequence_1,
        aligned_sequence_2,
    )

    return {
        "sequence_id_1": sequence_id_1,
        "sequence_id_2": sequence_id_2,
        "mode": mode,
        "alignment_score": round(alignment_score, 4),
        "aligned_sequence_1": aligned_sequence_1,
        "aligned_sequence_2": aligned_sequence_2,
        **statistics,
    }


def align_protein_sequences_fasta(
    file_path: str | Path,
    mode: str = "global",
    match_score: float = 2.0,
    mismatch_score: float = -1.0,
    open_gap_score: float = -10.0,
    extend_gap_score: float = -0.5,
) -> list[dict]:
    """Perform all unique pairwise protein alignments in a FASTA file."""
    records = list(SeqIO.parse(Path(file_path), "fasta"))

    if len(records) < 2:
        raise ValueError("At least two FASTA sequences are required.")

    results = []

    for record_1, record_2 in combinations(records, 2):
        results.append(
            align_protein_sequences(
                record_1.id,
                record_1.seq,
                record_2.id,
                record_2.seq,
                mode=mode,
                match_score=match_score,
                mismatch_score=mismatch_score,
                open_gap_score=open_gap_score,
                extend_gap_score=extend_gap_score,
            )
        )

    return results
