import pytest

from bio_toolkit.variant_analyzer import (
    call_variants,
    call_variants_fasta,
    summarize_variants,
)


def test_detects_single_snp():
    variants = call_variants("ref", "ACGT", "sample", "ATGT")
    assert variants == [
        {
            "type": "snp",
            "position": 2,
            "reference": "C",
            "alternate": "T",
            "length": 1,
        }
    ]


def test_detects_multiple_snps():
    variants = call_variants("ref", "ACGTAC", "sample", "ATGTTC")
    assert [variant["position"] for variant in variants] == [2, 5]


def test_identical_sequences_have_no_variants():
    assert call_variants("ref", "ACGT", "sample", "ACGT") == []


def test_detects_insertion():
    variants = call_variants("ref", "ACGT", "sample", "ACTGT")
    assert variants == [
        {
            "type": "insertion",
            "position": 2,
            "reference": "",
            "alternate": "T",
            "length": 1,
        }
    ]


def test_detects_deletion():
    variants = call_variants("ref", "ACTGT", "sample", "ACGT")
    assert variants == [
        {
            "type": "deletion",
            "position": 3,
            "reference": "T",
            "alternate": "",
            "length": 1,
        }
    ]


def test_detects_multiple_base_insertion():
    variants = call_variants("ref", "ACGT", "sample", "ACGGGT")
    assert len(variants) == 1
    assert variants[0]["type"] == "insertion"
    assert variants[0]["alternate"] == "GG"
    assert variants[0]["length"] == 2


def test_detects_multiple_base_deletion():
    variants = call_variants("ref", "ACGGGT", "sample", "ACGT")
    assert len(variants) == 1
    assert variants[0]["type"] == "deletion"
    assert variants[0]["reference"] == "GG"
    assert variants[0]["length"] == 2


def test_detects_leading_insertion():
    variants = call_variants("ref", "ACGT", "sample", "TACGT")
    assert variants[0]["type"] == "insertion"
    assert variants[0]["position"] == 0


def test_detects_trailing_insertion():
    variants = call_variants("ref", "ACGT", "sample", "ACGTA")
    assert variants[0]["type"] == "insertion"
    assert variants[0]["position"] == 4


def test_detects_trailing_deletion():
    variants = call_variants("ref", "ACGTA", "sample", "ACGT")
    assert variants[0]["type"] == "deletion"
    assert variants[0]["position"] == 5


def test_ignores_ambiguous_nucleotide_differences():
    assert call_variants("ref", "ACNT", "sample", "ATNT") == [
        {
            "type": "snp",
            "position": 2,
            "reference": "C",
            "alternate": "T",
            "length": 1,
        }
    ]


def test_accepts_lowercase_sequences():
    variants = call_variants("ref", "acgt", "sample", "atgt")
    assert variants[0]["reference"] == "C"
    assert variants[0]["alternate"] == "T"


@pytest.mark.parametrize(
    ("reference", "sample"),
    [
        ("", "ACGT"),
        ("ACGT", ""),
        ("ACGX", "ACGT"),
        ("ACGT", "ACGX"),
        (123, "ACGT"),
        ("ACGT", None),
    ],
)
def test_rejects_invalid_sequences(reference, sample):
    with pytest.raises((TypeError, ValueError)):
        call_variants("ref", reference, "sample", sample)


def test_rejects_invalid_sequence_identifiers():
    with pytest.raises(ValueError):
        call_variants("", "ACGT", "sample", "ACGT")


def test_fasta_variant_calling(tmp_path):
    fasta = tmp_path / "sequences.fasta"
    fasta.write_text(">reference\nACGT\n>sample\nATGT\n", encoding="utf-8")

    variants = call_variants_fasta(fasta, "reference", "sample")
    assert variants[0]["position"] == 2
    assert variants[0]["type"] == "snp"


def test_fasta_rejects_missing_reference(tmp_path):
    fasta = tmp_path / "sequences.fasta"
    fasta.write_text(">sample\nACGT\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Reference ID not found"):
        call_variants_fasta(fasta, "reference", "sample")


def test_fasta_rejects_missing_sample(tmp_path):
    fasta = tmp_path / "sequences.fasta"
    fasta.write_text(">reference\nACGT\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Sample ID not found"):
        call_variants_fasta(fasta, "reference", "sample")


def test_fasta_rejects_identical_identifiers(tmp_path):
    fasta = tmp_path / "sequences.fasta"
    fasta.write_text(">reference\nACGT\n", encoding="utf-8")

    with pytest.raises(ValueError, match="different"):
        call_variants_fasta(fasta, "reference", "reference")


def test_fasta_rejects_empty_identifiers():
    with pytest.raises(ValueError):
        call_variants_fasta("sequences.fasta", "", "sample")


def test_fasta_rejects_duplicate_identifiers(tmp_path):
    fasta = tmp_path / "sequences.fasta"
    fasta.write_text(
        ">reference\nACGT\n>reference\nATGT\n>sample\nACGT\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate FASTA identifier"):
        call_variants_fasta(fasta, "reference", "sample")


def test_summarizes_variant_types():
    variants = [
        {"type": "snp", "length": 1},
        {"type": "snp", "length": 1},
        {"type": "insertion", "length": 3},
        {"type": "deletion", "length": 2},
    ]

    assert summarize_variants(variants) == {
        "snp_count": 2,
        "insertion_count": 1,
        "deletion_count": 1,
        "inserted_bases": 3,
        "deleted_bases": 2,
        "total_variants": 4,
    }


def test_summarizes_empty_variant_list():
    assert summarize_variants([]) == {
        "snp_count": 0,
        "insertion_count": 0,
        "deletion_count": 0,
        "inserted_bases": 0,
        "deleted_bases": 0,
        "total_variants": 0,
    }


def test_rejects_non_list_variants():
    with pytest.raises(TypeError):
        summarize_variants("invalid")


@pytest.mark.parametrize(
    "variant",
    [
        "invalid",
        {},
        {"type": "unknown", "length": 1},
        {"type": "snp", "length": 0},
        {"type": "snp", "length": -1},
        {"type": "snp", "length": True},
        {"type": "snp", "length": 1.5},
    ],
)
def test_rejects_invalid_variant_entries(variant):
    with pytest.raises((TypeError, ValueError)):
        summarize_variants([variant])
