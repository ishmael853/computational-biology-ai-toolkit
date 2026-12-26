from collections import Counter

from Bio import SeqIO
from Bio.Seq import Seq

VALID_RNA_NUCLEOTIDES = set("ACGU")

IUPAC_RNA_GC_FRACTIONS = {
    "A": 0.0,
    "C": 1.0,
    "G": 1.0,
    "U": 0.0,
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

VALID_RNA_SYMBOLS = set(IUPAC_RNA_GC_FRACTIONS)

RNA_NUCLEOTIDE_SETS = {
    "A": "A",
    "C": "C",
    "G": "G",
    "U": "U",
    "R": "AG",
    "Y": "CU",
    "S": "GC",
    "W": "AU",
    "K": "GU",
    "M": "AC",
    "B": "CGU",
    "D": "AGU",
    "H": "ACU",
    "V": "ACG",
    "N": "ACGU",
}

VALID_DNA_SYMBOLS = set("ATGCRYSWKMBDHVN")


def _normalize_rna_sequence(sequence):
    if not isinstance(sequence, (str, Seq)):
        raise TypeError("sequence must be a string or Bio.Seq.Seq object.")

    normalized = str(sequence).upper().strip()

    if not normalized:
        raise ValueError("RNA sequence cannot be empty.")

    if any(character.isspace() for character in normalized):
        raise ValueError("RNA sequence cannot contain internal whitespace.")

    invalid = set(normalized) - VALID_RNA_SYMBOLS

    if invalid:
        raise ValueError(f"Invalid RNA characters: {', '.join(sorted(invalid))}")

    return normalized


def analyze_rna_sequence(sequence_id, sequence):
    """Analyze an RNA sequence using IUPAC ambiguity codes."""
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise ValueError("sequence_id must be a non-empty string.")

    normalized = _normalize_rna_sequence(sequence)
    counts = Counter(normalized)
    length = len(normalized)

    expected_gc = sum(IUPAC_RNA_GC_FRACTIONS[symbol] for symbol in normalized)

    ambiguous_count = sum(
        counts[symbol] for symbol in VALID_RNA_SYMBOLS - VALID_RNA_NUCLEOTIDES
    )

    return {
        "sequence_id": sequence_id,
        "length": length,
        "A": counts["A"],
        "U": counts["U"],
        "G": counts["G"],
        "C": counts["C"],
        "ambiguous_count": ambiguous_count,
        "GC_content": round(expected_gc / length * 100, 2),
    }


def calculate_rna_composition(sequence):
    """Calculate expected A, U, G and C counts."""
    normalized = _normalize_rna_sequence(sequence)
    composition = {"A": 0.0, "U": 0.0, "G": 0.0, "C": 0.0}

    for symbol in normalized:
        represented = RNA_NUCLEOTIDE_SETS[symbol]
        contribution = 1.0 / len(represented)

        for nucleotide in represented:
            composition[nucleotide] += contribution

    return {base: round(count, 10) for base, count in composition.items()}


def calculate_rna_frequencies(sequence):
    """Calculate expected A, U, G and C percentages."""
    normalized = _normalize_rna_sequence(sequence)
    composition = calculate_rna_composition(normalized)

    return {
        base: round(count / len(normalized) * 100, 2)
        for base, count in composition.items()
    }


def transcribe_dna_to_rna(sequence):
    """Transcribe a DNA sequence into RNA, preserving IUPAC ambiguity."""
    if not isinstance(sequence, (str, Seq)):
        raise TypeError("sequence must be a string or Bio.Seq.Seq object.")

    normalized = str(sequence).upper().strip()

    if not normalized:
        raise ValueError("DNA sequence cannot be empty.")

    if any(character.isspace() for character in normalized):
        raise ValueError("DNA sequence cannot contain internal whitespace.")

    invalid = set(normalized) - VALID_DNA_SYMBOLS

    if invalid:
        raise ValueError(f"Invalid DNA characters: {', '.join(sorted(invalid))}")

    return normalized.replace("T", "U")


def analyze_rna_fasta(file_path):
    """Analyze every RNA sequence in a FASTA file."""
    results = []

    for record in SeqIO.parse(file_path, "fasta"):
        results.append(analyze_rna_sequence(record.id, record.seq))

    if not results:
        raise ValueError("No FASTA sequences found.")

    return results
