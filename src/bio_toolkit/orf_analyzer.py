"""Six-frame open reading frame (ORF) detection and analysis."""

from pathlib import Path

from Bio import SeqIO
from Bio.Data import CodonTable
from Bio.Seq import Seq

from bio_toolkit.codon_analyzer import _get_codon_table
from bio_toolkit.sequence_analyzer import reverse_complement

_VALID_DNA_SYMBOLS = set("ATGCRYSWKMBDHVN")


def _normalize_sequence(sequence: str | Seq) -> str:
    if not isinstance(sequence, (str, Seq)):
        raise TypeError("sequence must be a string or Bio.Seq.Seq object.")
    normalized = str(sequence).upper().strip()
    if not normalized:
        raise ValueError("DNA sequence cannot be empty.")
    invalid = set(normalized) - _VALID_DNA_SYMBOLS
    if invalid:
        raise ValueError(f"Invalid DNA characters: {', '.join(sorted(invalid))}")
    return normalized


def _translate_orf(
    coding_sequence: str, codon_table: CodonTable.NCBICodonTableDNA
) -> str:
    """Translate an ORF's coding sequence, using X for ambiguous codons."""
    protein = ["M"]
    forward_table = codon_table.forward_table
    for index in range(3, len(coding_sequence), 3):
        codon = coding_sequence[index : index + 3]
        protein.append(forward_table.get(codon, "X"))
    return "".join(protein)


def find_open_reading_frames(
    sequence: str | Seq,
    min_orf_length: int = 1,
    table: int | str = 1,
) -> list[dict]:
    """Find complete ORFs in all six frames.

    Coordinates are zero-based, half-open intervals on the original sequence.
    The nucleotide sequence includes the terminal stop codon; protein sequence
    excludes it. ``min_orf_length`` is measured in amino-acid residues.
    Nested start sites are retained. Incomplete ORFs are not reported.
    """
    normalized = _normalize_sequence(sequence)
    if isinstance(min_orf_length, bool) or not isinstance(min_orf_length, int):
        raise TypeError("min_orf_length must be an integer.")
    if min_orf_length < 1:
        raise ValueError("min_orf_length must be at least 1.")

    codon_table = _get_codon_table(table)
    start_codons = set(codon_table.start_codons)
    stop_codons = set(codon_table.stop_codons)
    sequence_length = len(normalized)
    results: list[dict] = []

    strands = (
        ("+", normalized),
        ("-", reverse_complement(normalized)),
    )
    for strand, oriented in strands:
        for offset in range(3):
            active_starts: list[int] = []
            for position in range(offset, len(oriented) - 2, 3):
                codon = oriented[position : position + 3]
                if codon in start_codons:
                    active_starts.append(position)
                if codon not in stop_codons:
                    continue

                end = position + 3
                for start in active_starts:
                    protein_length = (position - start) // 3
                    if protein_length < min_orf_length:
                        continue
                    orf_sequence = oriented[start:end]
                    if strand == "+":
                        genomic_start, genomic_end = start, end
                    else:
                        genomic_start = sequence_length - end
                        genomic_end = sequence_length - start
                    results.append(
                        {
                            "start": genomic_start,
                            "end": genomic_end,
                            "length": end - start,
                            "protein_length": protein_length,
                            "strand": strand,
                            "frame": offset + 1 if strand == "+" else -(offset + 1),
                            "start_codon": orf_sequence[:3],
                            "stop_codon": orf_sequence[-3:],
                            "nucleotide_sequence": orf_sequence,
                            "protein_sequence": _translate_orf(
                                orf_sequence[:-3], codon_table
                            ),
                            "genetic_code": codon_table.id,
                        }
                    )
                active_starts.clear()

    return sorted(
        results,
        key=lambda item: (item["start"], item["end"], item["strand"]),
    )


def analyze_orfs(
    sequence_id: str,
    sequence: str | Seq,
    min_orf_length: int = 1,
    table: int | str = 1,
) -> dict:
    """Analyze one sequence and return ORFs with summary metadata."""
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise ValueError("sequence_id must be a non-empty string.")
    normalized = _normalize_sequence(sequence)
    codon_table = _get_codon_table(table)
    orfs = find_open_reading_frames(normalized, min_orf_length, table)
    for orf in orfs:
        orf["sequence_id"] = sequence_id
    return {
        "sequence_id": sequence_id,
        "sequence_length": len(normalized),
        "orf_count": len(orfs),
        "genetic_code": codon_table.id,
        "minimum_orf_length": min_orf_length,
        "orfs": orfs,
    }


def analyze_orfs_fasta(
    file_path: str | Path,
    min_orf_length: int = 1,
    table: int | str = 1,
) -> list[dict]:
    """Analyze all records in a FASTA file."""
    results = [
        analyze_orfs(record.id, record.seq, min_orf_length, table)
        for record in SeqIO.parse(file_path, "fasta")
    ]
    if not results:
        raise ValueError("No FASTA sequences found.")
    return results
