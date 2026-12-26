from Bio import SeqIO

from bio_toolkit.sequence_analyzer import (
    VALID_DNA_SYMBOLS,
    calculate_nucleotide_composition,
)


def _validate_sequence(sequence):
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


def calculate_gc_skew(sequence):
    """Calculate GC skew: (G - C) / (G + C)."""
    composition = calculate_nucleotide_composition(_validate_sequence(sequence))
    denominator = composition["G"] + composition["C"]

    if denominator == 0:
        return None

    return round((composition["G"] - composition["C"]) / denominator, 4)


def calculate_at_skew(sequence):
    """Calculate AT skew: (A - T) / (A + T)."""
    composition = calculate_nucleotide_composition(_validate_sequence(sequence))
    denominator = composition["A"] + composition["T"]

    if denominator == 0:
        return None

    return round((composition["A"] - composition["T"]) / denominator, 4)


def calculate_gc_windows(sequence, window_size, step_size=None):
    """Calculate GC content for sliding windows using 1-based coordinates."""
    sequence = _validate_sequence(sequence)

    if not isinstance(window_size, int) or isinstance(window_size, bool):
        raise TypeError("window_size must be an integer.")

    if window_size <= 0:
        raise ValueError("window_size must be greater than zero.")

    if window_size > len(sequence):
        raise ValueError("window_size cannot exceed sequence length.")

    if step_size is None:
        step_size = window_size

    if not isinstance(step_size, int) or isinstance(step_size, bool):
        raise TypeError("step_size must be an integer.")

    if step_size <= 0:
        raise ValueError("step_size must be greater than zero.")

    windows = []

    for start in range(0, len(sequence) - window_size + 1, step_size):
        window = sequence[start : start + window_size]
        composition = calculate_nucleotide_composition(window)
        gc_content = ((composition["G"] + composition["C"]) / window_size) * 100

        windows.append(
            {
                "start": start + 1,
                "end": start + window_size,
                "length": window_size,
                "GC_content": round(gc_content, 2),
            }
        )

    return windows


def analyze_genome(sequence_id, sequence):
    """Calculate genome composition, GC/AT content, and nucleotide skew."""
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise ValueError("sequence_id must be a non-empty string.")

    sequence = _validate_sequence(sequence)
    composition = calculate_nucleotide_composition(sequence)
    length = len(sequence)

    gc_content = ((composition["G"] + composition["C"]) / length) * 100
    at_content = ((composition["A"] + composition["T"]) / length) * 100

    return {
        "sequence_id": sequence_id,
        "length": length,
        "A": composition["A"],
        "T": composition["T"],
        "G": composition["G"],
        "C": composition["C"],
        "GC_content": round(gc_content, 2),
        "AT_content": round(at_content, 2),
        "GC_skew": calculate_gc_skew(sequence),
        "AT_skew": calculate_at_skew(sequence),
        "ambiguous_count": sum(nucleotide not in "ATGC" for nucleotide in sequence),
    }


def analyze_genome_fasta(file_path):
    """Analyze every DNA genome record in a FASTA file."""
    results = []

    for record in SeqIO.parse(file_path, "fasta"):
        results.append(analyze_genome(record.id, str(record.seq)))

    if not results:
        raise ValueError("No FASTA sequences found.")

    return results
