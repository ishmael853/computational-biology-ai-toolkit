"""
Trusted reference implementation for DNA GC-content calculation.

Supports standard DNA nucleotides and IUPAC ambiguity codes.
Ambiguous bases contribute their expected GC fraction, assuming
equal probability among the nucleotides they represent.
"""

IUPAC_GC_FRACTIONS = {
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


def calculate_gc_content_reference(sequence):
    """Calculate expected GC percentage for a DNA sequence."""

    sequence = str(sequence).upper().strip()

    if not sequence:
        raise ValueError("DNA sequence cannot be empty.")

    invalid = set(sequence) - set(IUPAC_GC_FRACTIONS)

    if invalid:
        raise ValueError(
            f"Invalid DNA characters: {', '.join(sorted(invalid))}"
        )

    expected_gc = sum(
        IUPAC_GC_FRACTIONS[nucleotide]
        for nucleotide in sequence
    )

    return (expected_gc / len(sequence)) * 100
