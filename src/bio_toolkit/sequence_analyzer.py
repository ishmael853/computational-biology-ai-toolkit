from collections import Counter

from Bio import SeqIO
from Bio.Seq import Seq

VALID_NUCLEOTIDES = set("ATGC")

# Expected GC contribution for each IUPAC DNA ambiguity code.
# Values represent the expected GC fraction of that symbol.
IUPAC_GC_FRACTIONS = {
    "A": 0.0,
    "T": 0.0,
    "G": 1.0,
    "C": 1.0,
    "R": 0.5,  # A or G
    "Y": 0.5,  # C or T
    "S": 1.0,  # G or C
    "W": 0.0,  # A or T
    "K": 0.5,  # G or T
    "M": 0.5,  # A or C
    "B": 2 / 3,  # C, G or T
    "D": 1 / 3,  # A, G or T
    "H": 1 / 3,  # A, C or T
    "V": 2 / 3,  # A, C or G
    "N": 0.5,  # Any nucleotide
}

VALID_DNA_SYMBOLS = set(IUPAC_GC_FRACTIONS)


def analyze_sequence(sequence_id, sequence):
    """
    Analyze a DNA sequence using IUPAC ambiguity codes.

    GC content uses expected contributions for ambiguous bases,
    assuming equal probability for each represented nucleotide.
    """

    if not isinstance(sequence, (str, Seq)):
        raise TypeError("sequence must be a string or Bio.Seq.Seq object.")

    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise ValueError("sequence_id must be a non-empty string.")

    sequence = str(sequence).upper().strip()

    if not sequence:
        raise ValueError("DNA sequence cannot be empty.")

    invalid = set(sequence) - VALID_DNA_SYMBOLS

    if invalid:
        raise ValueError(f"Invalid DNA characters: {', '.join(sorted(invalid))}")

    counts = Counter(sequence)
    length = len(sequence)

    expected_gc = sum(IUPAC_GC_FRACTIONS[nucleotide] for nucleotide in sequence)

    gc_content = (expected_gc / length) * 100

    ambiguous_count = sum(
        counts[symbol] for symbol in VALID_DNA_SYMBOLS - VALID_NUCLEOTIDES
    )

    return {
        "sequence_id": sequence_id,
        "length": length,
        "A": counts["A"],
        "T": counts["T"],
        "G": counts["G"],
        "C": counts["C"],
        "ambiguous_count": ambiguous_count,
        "GC_content": round(gc_content, 2),
    }


def analyze_fasta(file_path):
    """
    Read a FASTA file and analyze every DNA sequence.
    """

    results = []

    for record in SeqIO.parse(file_path, "fasta"):
        result = analyze_sequence(record.id, record.seq)

        results.append(result)

    if not results:
        raise ValueError("No FASTA sequences found.")

    return results


def calculate_nucleotide_composition(sequence):
    """Calculate expected A, T, G and C counts, including IUPAC ambiguity."""
    if not isinstance(sequence, (str, Seq)):
        raise TypeError("sequence must be a string or Bio.Seq.Seq object.")

    sequence = str(sequence).upper().strip()

    if not sequence:
        raise ValueError("DNA sequence cannot be empty.")

    invalid = set(sequence) - VALID_DNA_SYMBOLS
    if invalid:
        raise ValueError(f"Invalid DNA characters: {', '.join(sorted(invalid))}")

    composition = {"A": 0.0, "T": 0.0, "G": 0.0, "C": 0.0}

    nucleotide_sets = {
        "A": "A",
        "T": "T",
        "G": "G",
        "C": "C",
        "R": "AG",
        "Y": "CT",
        "S": "GC",
        "W": "AT",
        "K": "GT",
        "M": "AC",
        "B": "CGT",
        "D": "AGT",
        "H": "ACT",
        "V": "ACG",
        "N": "ATGC",
    }

    for symbol in sequence:
        represented = nucleotide_sets[symbol]
        contribution = 1.0 / len(represented)

        for nucleotide in represented:
            composition[nucleotide] += contribution

    return {base: round(count, 10) for base, count in composition.items()}


def calculate_nucleotide_frequencies(sequence):
    """Calculate expected A, T, G and C percentages."""
    composition = calculate_nucleotide_composition(sequence)
    length = len(str(sequence).strip())

    return {base: round(count / length * 100, 2) for base, count in composition.items()}


def reverse_complement(sequence):
    """Return the reverse complement of a DNA sequence using IUPAC codes."""
    if not isinstance(sequence, (str, Seq)):
        raise TypeError("sequence must be a string or Bio.Seq.Seq object.")

    sequence = str(sequence).upper().strip()

    if not sequence:
        raise ValueError("DNA sequence cannot be empty.")

    invalid = set(sequence) - VALID_DNA_SYMBOLS
    if invalid:
        raise ValueError(f"Invalid DNA characters: {', '.join(sorted(invalid))}")

    complement = str.maketrans(
        "ATGCRYSWKMBDHVN",
        "TACGYRSWMKVHDBN",
    )

    return sequence.translate(complement)[::-1]
