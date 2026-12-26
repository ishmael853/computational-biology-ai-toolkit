from collections import Counter
from pathlib import Path

from Bio import SeqIO
from Bio.Data import CodonTable
from Bio.Seq import Seq

VALID_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")
AMBIGUOUS_AMINO_ACIDS = set("BJZXUO")
VALID_PROTEIN_SYMBOLS = VALID_AMINO_ACIDS | AMBIGUOUS_AMINO_ACIDS | {"*"}

VALID_DNA_SYMBOLS = set("ATGCRYSWKMBDHVN")
VALID_RNA_SYMBOLS = set("ACGURYSWKMBDHVN")


def _normalize_nucleotide_sequence(sequence, alphabet):
    if not isinstance(sequence, (str, Seq)):
        raise TypeError("sequence must be a string or Bio.Seq.Seq object.")

    normalized = str(sequence).upper().strip()

    if not normalized:
        raise ValueError("Nucleotide sequence cannot be empty.")

    if any(character.isspace() for character in normalized):
        raise ValueError("Nucleotide sequence cannot contain internal whitespace.")

    invalid = set(normalized) - alphabet
    if invalid:
        raise ValueError(f"Invalid nucleotide characters: {', '.join(sorted(invalid))}")

    if len(normalized) % 3 != 0:
        raise ValueError("Nucleotide sequence length must be divisible by 3.")

    return normalized


def _translate(sequence, table, stop_at_first_stop):
    if isinstance(table, str):
        if table not in CodonTable.unambiguous_dna_by_name:
            raise ValueError(f"Unknown genetic code table: {table}")
    elif (
        not isinstance(table, int)
        or isinstance(table, bool)
        or table not in CodonTable.unambiguous_dna_by_id
    ):
        raise ValueError(f"Unknown genetic code table: {table}")

    if not isinstance(stop_at_first_stop, bool):
        raise TypeError("stop_at_first_stop must be a boolean.")

    return str(
        Seq(sequence).translate(
            table=table,
            to_stop=stop_at_first_stop,
        )
    )


def translate_dna_to_protein(sequence, table=1, stop_at_first_stop=False):
    """Translate a DNA coding sequence into a protein sequence."""
    normalized = _normalize_nucleotide_sequence(sequence, VALID_DNA_SYMBOLS)
    return _translate(normalized, table, stop_at_first_stop)


def translate_rna_to_protein(sequence, table=1, stop_at_first_stop=False):
    """Translate an RNA coding sequence into a protein sequence."""
    normalized = _normalize_nucleotide_sequence(sequence, VALID_RNA_SYMBOLS)
    return _translate(normalized.replace("U", "T"), table, stop_at_first_stop)


def _normalize_protein_sequence(sequence):
    if not isinstance(sequence, (str, Seq)):
        raise TypeError("sequence must be a string or Bio.Seq.Seq object.")

    normalized = str(sequence).upper().strip()

    if not normalized:
        raise ValueError("Protein sequence cannot be empty.")

    if any(character.isspace() for character in normalized):
        raise ValueError("Protein sequence cannot contain internal whitespace.")

    invalid = set(normalized) - VALID_PROTEIN_SYMBOLS
    if invalid:
        raise ValueError(f"Invalid amino acid characters: {', '.join(sorted(invalid))}")

    return normalized


def analyze_protein_sequence(sequence_id, sequence):
    """Analyze protein length, amino acid counts, and ambiguous residues."""
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise ValueError("sequence_id must be a non-empty string.")

    normalized = _normalize_protein_sequence(sequence)
    counts = Counter(normalized)

    return {
        "sequence_id": sequence_id,
        "length": len(normalized),
        "amino_acid_counts": {
            amino_acid: counts[amino_acid] for amino_acid in sorted(VALID_AMINO_ACIDS)
        },
        "ambiguous_count": sum(
            counts[amino_acid] for amino_acid in AMBIGUOUS_AMINO_ACIDS
        ),
        "stop_count": counts["*"],
    }


def calculate_amino_acid_composition(sequence):
    """Calculate counts for standard and ambiguous amino acid symbols."""
    normalized = _normalize_protein_sequence(sequence)
    counts = Counter(normalized)

    return {
        amino_acid: counts[amino_acid] for amino_acid in sorted(VALID_PROTEIN_SYMBOLS)
    }


def calculate_amino_acid_frequencies(sequence):
    """Calculate amino acid frequencies as percentages of sequence length."""
    normalized = _normalize_protein_sequence(sequence)
    composition = calculate_amino_acid_composition(normalized)

    return {
        amino_acid: round(count / len(normalized) * 100, 2)
        for amino_acid, count in composition.items()
    }


def analyze_protein_fasta(file_path):
    """Analyze every protein sequence in a FASTA file."""
    results = []

    for record in SeqIO.parse(Path(file_path), "fasta"):
        results.append(analyze_protein_sequence(record.id, record.seq))

    if not results:
        raise ValueError("No FASTA sequences found.")

    return results
