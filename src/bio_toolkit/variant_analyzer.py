from pathlib import Path

from Bio import SeqIO
from Bio.Seq import Seq

from bio_toolkit.alignment_analyzer import align_sequences

UNAMBIGUOUS_DNA = frozenset("ACGT")


def call_variants(
    reference_id: str,
    reference: str | Seq,
    sample_id: str,
    sample: str | Seq,
) -> list[dict]:
    """Identify definite SNPs, insertions, and deletions."""
    alignment = align_sequences(
        reference_id,
        reference,
        sample_id,
        sample,
        mode="global",
    )

    aligned_reference = alignment["aligned_sequence1"]
    aligned_sample = alignment["aligned_sequence2"]

    variants = []
    reference_position = 0
    index = 0

    while index < len(aligned_reference):
        ref_base = aligned_reference[index]
        sample_base = aligned_sample[index]

        if ref_base == "-" and sample_base != "-":
            inserted = []

            while (
                index < len(aligned_reference)
                and aligned_reference[index] == "-"
                and aligned_sample[index] != "-"
            ):
                inserted.append(aligned_sample[index])
                index += 1

            alternate = "".join(inserted)

            if set(alternate) <= UNAMBIGUOUS_DNA:
                variants.append(
                    {
                        "type": "insertion",
                        "position": reference_position,
                        "reference": "",
                        "alternate": alternate,
                        "length": len(alternate),
                    }
                )
            continue

        if ref_base != "-" and sample_base == "-":
            deleted = []
            start_position = reference_position + 1

            while (
                index < len(aligned_reference)
                and aligned_reference[index] != "-"
                and aligned_sample[index] == "-"
            ):
                deleted.append(aligned_reference[index])
                reference_position += 1
                index += 1

            reference_allele = "".join(deleted)

            if set(reference_allele) <= UNAMBIGUOUS_DNA:
                variants.append(
                    {
                        "type": "deletion",
                        "position": start_position,
                        "reference": reference_allele,
                        "alternate": "",
                        "length": len(reference_allele),
                    }
                )
            continue

        if (
            ref_base != sample_base
            and ref_base in UNAMBIGUOUS_DNA
            and sample_base in UNAMBIGUOUS_DNA
        ):
            variants.append(
                {
                    "type": "snp",
                    "position": reference_position + 1,
                    "reference": ref_base,
                    "alternate": sample_base,
                    "length": 1,
                }
            )

        reference_position += 1
        index += 1

    return variants


def call_variants_fasta(
    file_path: str | Path,
    reference_id: str,
    sample_id: str,
) -> list[dict]:
    """Call variants between two identified records in a FASTA file."""
    if not isinstance(reference_id, str) or not reference_id.strip():
        raise ValueError("reference_id must be a non-empty string")

    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("sample_id must be a non-empty string")

    if reference_id == sample_id:
        raise ValueError("Reference and sample IDs must be different")

    records = list(SeqIO.parse(file_path, "fasta"))
    sequences = {}

    for record in records:
        if record.id in sequences:
            raise ValueError(f"Duplicate FASTA identifier: {record.id}")
        sequences[record.id] = record.seq

    if reference_id not in sequences:
        raise ValueError(f"Reference ID not found: {reference_id}")

    if sample_id not in sequences:
        raise ValueError(f"Sample ID not found: {sample_id}")

    return call_variants(
        reference_id,
        sequences[reference_id],
        sample_id,
        sequences[sample_id],
    )


def summarize_variants(variants: list[dict]) -> dict:
    """Summarize SNP, insertion, and deletion calls."""
    if not isinstance(variants, list):
        raise TypeError("variants must be a list")

    counts = {
        "snp_count": 0,
        "insertion_count": 0,
        "deletion_count": 0,
        "inserted_bases": 0,
        "deleted_bases": 0,
        "total_variants": len(variants),
    }

    for variant in variants:
        if not isinstance(variant, dict):
            raise TypeError("Each variant must be a dictionary")

        variant_type = variant.get("type")
        length = variant.get("length")

        if variant_type not in ("snp", "insertion", "deletion"):
            raise ValueError("Unknown variant type")

        if isinstance(length, bool) or not isinstance(length, int) or length < 1:
            raise ValueError("Variant length must be a positive integer")

        if variant_type == "snp":
            counts["snp_count"] += 1
        elif variant_type == "insertion":
            counts["insertion_count"] += 1
            counts["inserted_bases"] += length
        else:
            counts["deletion_count"] += 1
            counts["deleted_bases"] += length

    return counts
