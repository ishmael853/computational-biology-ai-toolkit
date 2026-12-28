"""K-mer counting and comparison utilities for DNA sequences."""

from collections import Counter
from pathlib import Path

from Bio import SeqIO

from bio_toolkit.sequence_analyzer import (
    VALID_DNA_SYMBOLS,
    reverse_complement,
)


def _validate_sequence(sequence: str) -> str:
    """Validate and normalize a DNA sequence."""
    if not isinstance(sequence, str):
        raise TypeError("sequence must be a string.")

    sequence = sequence.upper().strip()

    if not sequence:
        raise ValueError("DNA sequence cannot be empty.")

    invalid = set(sequence) - VALID_DNA_SYMBOLS

    if invalid:
        raise ValueError(f"Invalid DNA characters: {', '.join(sorted(invalid))}")

    return sequence


def _validate_k(k: int, sequence_length: int) -> None:
    """Validate a k-mer length against a sequence length."""
    if not isinstance(k, int) or isinstance(k, bool):
        raise TypeError("k must be an integer.")

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if k > sequence_length:
        raise ValueError("k cannot exceed sequence length.")


def _canonicalize_kmer(kmer: str) -> str:
    """Return the lexicographically smaller strand representation."""
    reverse = reverse_complement(kmer)
    return min(kmer, reverse)


def count_kmers(
    sequence: str,
    k: int,
    canonicalize_reverse_complements: bool = False,
) -> dict[str, int]:
    """Count overlapping k-mers in a DNA sequence."""
    sequence = _validate_sequence(sequence)
    _validate_k(k, len(sequence))

    if not isinstance(canonicalize_reverse_complements, bool):
        raise TypeError("canonicalize_reverse_complements must be a boolean.")

    counts: Counter[str] = Counter()

    for start in range(len(sequence) - k + 1):
        kmer = sequence[start : start + k]

        if canonicalize_reverse_complements:
            kmer = _canonicalize_kmer(kmer)

        counts[kmer] += 1

    return dict(sorted(counts.items()))


def analyze_kmers(
    sequence_id: str,
    sequence: str,
    k: int,
    canonicalize_reverse_complements: bool = False,
) -> dict:
    """Analyze k-mer abundance and frequency in a DNA sequence."""
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise ValueError("sequence_id must be a non-empty string.")

    sequence = _validate_sequence(sequence)
    _validate_k(k, len(sequence))

    counts = count_kmers(
        sequence,
        k,
        canonicalize_reverse_complements,
    )

    total_kmers = len(sequence) - k + 1
    frequencies = {
        kmer: round(count / total_kmers * 100, 4) for kmer, count in counts.items()
    }

    repeated = {kmer: count for kmer, count in counts.items() if count > 1}

    return {
        "sequence_id": sequence_id,
        "sequence_length": len(sequence),
        "k": k,
        "canonicalized": canonicalize_reverse_complements,
        "total_kmers": total_kmers,
        "unique_kmers": len(counts),
        "repeated_kmers": len(repeated),
        "counts": counts,
        "frequencies": frequencies,
        "repeated": repeated,
    }


def analyze_kmer_sizes(
    sequence_id: str,
    sequence: str,
    k_values: list[int],
    canonicalize_reverse_complements: bool = False,
) -> list[dict]:
    """Analyze a sequence using multiple k-mer lengths."""
    if not isinstance(k_values, list) or not k_values:
        raise ValueError("k_values must be a non-empty list.")

    sequence = _validate_sequence(sequence)

    if not isinstance(canonicalize_reverse_complements, bool):
        raise TypeError("canonicalize_reverse_complements must be a boolean.")

    results = []
    seen = set()

    for k in k_values:
        _validate_k(k, len(sequence))

        if k in seen:
            raise ValueError("k_values must contain unique values.")

        seen.add(k)

        results.append(
            analyze_kmers(
                sequence_id,
                sequence,
                k,
                canonicalize_reverse_complements,
            )
        )

    return results


def analyze_kmer_fasta(
    file_path: str | Path,
    k: int,
    canonicalize_reverse_complements: bool = False,
) -> list[dict]:
    """Analyze k-mer profiles for every record in a FASTA file."""
    results = []

    for record in SeqIO.parse(file_path, "fasta"):
        results.append(
            analyze_kmers(
                record.id,
                str(record.seq),
                k,
                canonicalize_reverse_complements,
            )
        )

    if not results:
        raise ValueError("No FASTA sequences found.")

    return results


def compare_kmer_profiles(
    profile_a: dict,
    profile_b: dict,
) -> dict:
    """Compare two k-mer profiles using Jaccard similarity."""
    for profile in (profile_a, profile_b):
        if not isinstance(profile, dict):
            raise TypeError("Each k-mer profile must be a dictionary.")

        required = {"k", "canonicalized", "counts"}
        if not required.issubset(profile):
            raise ValueError("K-mer profile is missing required fields.")

        k = profile["k"]
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("Profile k must be a positive integer.")

        if not isinstance(profile["canonicalized"], bool):
            raise ValueError("Profile canonicalized must be a boolean.")

        counts = profile["counts"]
        if not isinstance(counts, dict):
            raise TypeError("Profile counts must be a dictionary.")

        for kmer, count in counts.items():
            if (
                not isinstance(kmer, str)
                or len(kmer) != k
                or not kmer
                or set(kmer) - VALID_DNA_SYMBOLS
            ):
                raise ValueError("Profile contains an invalid k-mer.")

            if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
                raise ValueError("K-mer counts must be positive integers.")

    if profile_a["k"] != profile_b["k"]:
        raise ValueError("Profiles must use the same k value.")

    if profile_a["canonicalized"] != profile_b["canonicalized"]:
        raise ValueError("Profiles must use the same canonicalization setting.")

    kmers_a = set(profile_a["counts"])
    kmers_b = set(profile_b["counts"])

    intersection = kmers_a & kmers_b
    union = kmers_a | kmers_b

    similarity = len(intersection) / len(union) if union else 0.0

    return {
        "k": profile_a["k"],
        "canonicalized": profile_a["canonicalized"],
        "shared_kmers": sorted(intersection),
        "unique_to_a": sorted(kmers_a - kmers_b),
        "unique_to_b": sorted(kmers_b - kmers_a),
        "intersection_size": len(intersection),
        "union_size": len(union),
        "jaccard_similarity": round(similarity, 4),
    }
