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


def compare_genome_analyses(analyses):
    """Summarize and compare metrics across multiple genome analyses."""
    from math import isfinite
    from statistics import fmean

    if not isinstance(analyses, list) or not analyses:
        raise ValueError("analyses must be a non-empty list.")

    identifiers = set()

    for analysis in analyses:
        if not isinstance(analysis, dict):
            raise TypeError("Each genome analysis must be a dictionary.")

        required = {
            "sequence_id",
            "length",
            "GC_content",
            "GC_skew",
            "AT_skew",
        }
        if not required.issubset(analysis):
            raise ValueError("Genome analysis is missing required fields.")

        sequence_id = analysis["sequence_id"]
        if not isinstance(sequence_id, str) or not sequence_id.strip():
            raise ValueError("Sequence identifiers must be non-empty strings.")
        normalized_id = sequence_id.strip()
        if normalized_id in identifiers:
            raise ValueError("Sequence identifiers must be unique.")
        identifiers.add(normalized_id)

        length = analysis["length"]
        if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
            raise ValueError("Genome length must be a positive integer.")

        gc_content = analysis["GC_content"]
        if (
            not isinstance(gc_content, (int, float))
            or isinstance(gc_content, bool)
            or not isfinite(gc_content)
            or not 0 <= gc_content <= 100
        ):
            raise ValueError("GC content must be a finite number between 0 and 100.")

        for skew_name in ("GC_skew", "AT_skew"):
            skew = analysis[skew_name]
            if skew is not None and (
                not isinstance(skew, (int, float))
                or isinstance(skew, bool)
                or not isfinite(skew)
                or not -1 <= skew <= 1
            ):
                raise ValueError(f"{skew_name} must be null or between -1 and 1.")

    lengths = [analysis["length"] for analysis in analyses]
    gc_values = [analysis["GC_content"] for analysis in analyses]
    mean_gc = fmean(gc_values)

    return {
        "sequence_count": len(analyses),
        "total_length": sum(lengths),
        "length_range": {
            "minimum": min(lengths),
            "maximum": max(lengths),
            "mean": round(fmean(lengths), 2),
        },
        "GC_content": {
            "minimum": min(gc_values),
            "maximum": max(gc_values),
            "mean": round(mean_gc, 2),
        },
        "sequences": [
            {
                "sequence_id": analysis["sequence_id"],
                "length": analysis["length"],
                "GC_content": analysis["GC_content"],
                "GC_content_delta": round(analysis["GC_content"] - mean_gc, 2),
                "GC_skew": analysis["GC_skew"],
                "AT_skew": analysis["AT_skew"],
            }
            for analysis in analyses
        ],
    }
