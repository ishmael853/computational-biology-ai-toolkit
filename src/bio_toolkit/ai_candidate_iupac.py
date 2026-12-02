"""
Simulated candidate implementation with IUPAC DNA support.

This is a locally written demonstration candidate, not output
from an external AI model.
"""

GC_CONTRIBUTIONS = {
    "A": 0.0,
    "T": 0.0,
    "G": 1.0,
    "C": 1.0,
    "R": 0.5,
    "Y": 0.5,
    "S": 1.0,
    "W": 0.0,
    "K": 0.5,
    "M": 0.5,
    "B": 2 / 3,
    "D": 1 / 3,
    "H": 1 / 3,
    "V": 2 / 3,
    "N": 0.5,
}


def calculate_gc_content_iupac(sequence):
    """Calculate expected GC percentage with IUPAC ambiguity support."""

    sequence = str(sequence).upper().strip()

    if not sequence:
        raise ValueError("DNA sequence cannot be empty.")

    invalid = set(sequence) - set(GC_CONTRIBUTIONS)

    if invalid:
        raise ValueError(
            f"Invalid DNA characters: {', '.join(sorted(invalid))}"
        )

    expected_gc = sum(
        GC_CONTRIBUTIONS[nucleotide]
        for nucleotide in sequence
    )

    return (expected_gc / len(sequence)) * 100
