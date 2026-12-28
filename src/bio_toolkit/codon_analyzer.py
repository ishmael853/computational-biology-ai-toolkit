from collections import Counter
from itertools import product

from Bio import SeqIO
from Bio.Data import CodonTable
from Bio.Seq import Seq

VALID_DNA_BASES = set("ATGC")
DNA_CODONS = tuple("".join(codon) for codon in product("TCAG", repeat=3))


def _get_codon_table(table: int | str) -> CodonTable.NCBICodonTableDNA:
    if isinstance(table, bool):
        raise ValueError("Invalid genetic code table.")

    if isinstance(table, int):
        if table not in CodonTable.unambiguous_dna_by_id:
            raise ValueError(f"Unknown genetic code table: {table}")
        return CodonTable.unambiguous_dna_by_id[table]

    if isinstance(table, str):
        for codon_table in CodonTable.unambiguous_dna_by_id.values():
            if table.casefold() in {
                name.casefold() for name in codon_table.names if name
            }:
                return codon_table

    raise ValueError(f"Unknown genetic code table: {table}")


def _normalize_sequence(sequence):
    if not isinstance(sequence, (str, Seq)):
        raise TypeError("sequence must be a string or Bio.Seq.Seq object.")

    sequence = str(sequence).upper().strip()

    if not sequence:
        raise ValueError("DNA sequence cannot be empty.")

    invalid = set(sequence) - VALID_DNA_BASES

    if invalid:
        raise ValueError(f"Invalid DNA characters: {', '.join(sorted(invalid))}")

    if len(sequence) % 3:
        raise ValueError("DNA sequence length must be divisible by three.")

    return sequence


def calculate_codon_counts(sequence, table=1):
    """Calculate the occurrence count of every codon in a DNA sequence."""
    sequence = _normalize_sequence(sequence)
    _get_codon_table(table)

    counts = Counter(
        sequence[index : index + 3] for index in range(0, len(sequence), 3)
    )

    return {codon: counts[codon] for codon in DNA_CODONS}


def calculate_codon_frequencies(sequence, table=1):
    """Calculate each codon's percentage of all codons."""
    counts = calculate_codon_counts(sequence, table)
    total = sum(counts.values())

    return {codon: round(count / total * 100, 2) for codon, count in counts.items()}


def calculate_rscu(sequence, table=1):
    """Calculate relative synonymous codon usage for sense codons."""
    sequence = _normalize_sequence(sequence)
    codon_table = _get_codon_table(table)
    counts = calculate_codon_counts(sequence, table)

    synonymous_groups = {}

    for codon, amino_acid in codon_table.forward_table.items():
        synonymous_groups.setdefault(amino_acid, []).append(codon)

    rscu = {}

    for codons in synonymous_groups.values():
        total = sum(counts[codon] for codon in codons)
        mean_count = total / len(codons)

        for codon in codons:
            rscu[codon] = round(counts[codon] / mean_count, 6) if mean_count else 0.0

    return dict(sorted(rscu.items()))


def analyze_codon_usage(sequence_id, sequence, table=1):
    """Analyze codon usage, frequencies, RSCU and GC3."""
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise ValueError("sequence_id must be a non-empty string.")

    sequence = _normalize_sequence(sequence)
    codon_table = _get_codon_table(table)

    counts = calculate_codon_counts(sequence, table)
    frequencies = calculate_codon_frequencies(sequence, table)
    rscu = calculate_rscu(sequence, table)

    codon_count = len(sequence) // 3
    gc3_count = sum(sequence[index] in "GC" for index in range(2, len(sequence), 3))
    stop_count = sum(counts[codon] for codon in codon_table.stop_codons)

    return {
        "sequence_id": sequence_id,
        "length": len(sequence),
        "codon_count": codon_count,
        "codon_counts": counts,
        "codon_frequencies": frequencies,
        "rscu": rscu,
        "GC3": round(gc3_count / codon_count * 100, 2),
        "stop_count": stop_count,
        "genetic_code": codon_table.id,
    }


def analyze_codon_usage_fasta(file_path, table=1):
    """Analyze codon usage for every sequence in a FASTA file."""
    results = []

    for record in SeqIO.parse(file_path, "fasta"):
        results.append(analyze_codon_usage(record.id, record.seq, table))

    if not results:
        raise ValueError("No FASTA sequences found.")

    return results
