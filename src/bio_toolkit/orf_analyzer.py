from Bio.Seq import Seq

from bio_toolkit.sequence_analyzer import VALID_DNA_SYMBOLS, reverse_complement

START_CODON = "ATG"
STOP_CODONS = {"TAA", "TAG", "TGA"}


def _normalize_dna_sequence(sequence):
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

    return normalized


def _find_orfs_in_frame(sequence, frame, strand, original_length):
    results = []
    active_starts = []

    for position in range(frame, len(sequence) - 2, 3):
        codon = sequence[position : position + 3]

        if codon == START_CODON:
            active_starts.append(position)

        elif codon in STOP_CODONS:
            for start in active_starts:
                coding_sequence = sequence[start:position]
                protein = str(Seq(coding_sequence).translate())

                oriented_start = start + 1
                oriented_end = position + 3

                if strand == "+":
                    genomic_start = oriented_start
                    genomic_end = oriented_end
                else:
                    genomic_start = original_length - oriented_end + 1
                    genomic_end = original_length - oriented_start + 1

                results.append(
                    {
                        "start": genomic_start,
                        "end": genomic_end,
                        "strand": strand,
                        "frame": frame + 1 if strand == "+" else -(frame + 1),
                        "length_nt": oriented_end - oriented_start + 1,
                        "length_aa": len(protein),
                        "start_codon": START_CODON,
                        "stop_codon": codon,
                        "nucleotide_sequence": sequence[start : position + 3],
                        "protein_sequence": protein,
                    }
                )

            active_starts.clear()

    return results


def find_open_reading_frames(sequence):
    """Find complete ORFs across all six DNA reading frames.

    Coordinates are 1-based and inclusive, relative to the original
    input sequence. Nested ORFs sharing a stop codon are retained.
    """
    normalized = _normalize_dna_sequence(sequence)
    reverse = reverse_complement(normalized)

    results = []

    for strand, oriented_sequence in (("+", normalized), ("-", reverse)):
        for frame in range(3):
            results.extend(
                _find_orfs_in_frame(
                    oriented_sequence,
                    frame,
                    strand,
                    len(normalized),
                )
            )

    return sorted(
        results,
        key=lambda orf: (
            orf["start"],
            orf["end"],
            orf["strand"],
            orf["frame"],
        ),
    )
