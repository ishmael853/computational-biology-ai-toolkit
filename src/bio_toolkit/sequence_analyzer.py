
from Bio import SeqIO
from collections import Counter


VALID_NUCLEOTIDES = set("ATGC")


def analyze_sequence(sequence_id, sequence):
    """
    Analyze a DNA sequence and calculate its basic properties.
    """

    sequence = str(sequence).upper().strip()

    if not sequence:
        raise ValueError("DNA sequence cannot be empty.")

    invalid = set(sequence) - VALID_NUCLEOTIDES

    if invalid:
        raise ValueError(
            f"Invalid DNA characters: {', '.join(sorted(invalid))}"
        )

    counts = Counter(sequence)
    length = len(sequence)

    gc_content = (
        (counts["G"] + counts["C"]) / length
    ) * 100

    return {
        "sequence_id": sequence_id,
        "length": length,
        "A": counts["A"],
        "T": counts["T"],
        "G": counts["G"],
        "C": counts["C"],
        "GC_content": round(gc_content, 2)
    }


def analyze_fasta(file_path):
    """
    Read a FASTA file and analyze every DNA sequence.
    """

    results = []

    for record in SeqIO.parse(file_path, "fasta"):

        result = analyze_sequence(
            record.id,
            record.seq
        )

        results.append(result)

    if not results:
        raise ValueError("No FASTA sequences found.")

    return results
