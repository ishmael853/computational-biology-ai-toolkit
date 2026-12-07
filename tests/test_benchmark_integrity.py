import hashlib
import json

import pytest

from bio_toolkit.benchmark_integrity import (
    calculate_expected_gc_content_independently,
    calculate_sha256,
    load_benchmark_manifest,
    validate_dna_benchmark_science,
    validate_manifest,
    validate_provenance,
    verify_dataset_integrity,
    verify_file_checksum,
)


def valid_provenance():
    return {
        "dataset_creator": "ishmael853",
        "source_references": ["IUPAC nucleotide ambiguity code definitions"],
        "methodology": "Expected GC fraction based on represented nucleotides.",
        "review_status": "pending",
        "reviewer": None,
    }


def valid_manifest():
    return {
        "manifest_version": "1.0",
        "maintainer": "ishmael853",
        "datasets": {
            "dna_gc_content": {
                "file": "evaluation_dataset.json",
                "dataset_version": "3.0",
                "sha256": "a" * 64,
                "provenance": valid_provenance(),
            }
        },
    }


def test_calculate_sha256_returns_correct_hash(tmp_path):
    file_path = tmp_path / "benchmark.json"
    file_path.write_text('{"test": "DNA"}', encoding="utf-8")

    expected = hashlib.sha256(b'{"test": "DNA"}').hexdigest()

    assert calculate_sha256(file_path) == expected


def test_verify_file_checksum_accepts_correct_hash(tmp_path):
    file_path = tmp_path / "benchmark.json"
    file_path.write_text("ATGC", encoding="utf-8")

    checksum = hashlib.sha256(b"ATGC").hexdigest()

    assert verify_file_checksum(file_path, checksum) is True


def test_verify_file_checksum_rejects_modified_file(tmp_path):
    file_path = tmp_path / "benchmark.json"
    file_path.write_text("ATGC", encoding="utf-8")

    checksum = hashlib.sha256(b"AAAA").hexdigest()

    assert verify_file_checksum(file_path, checksum) is False


def test_verify_file_checksum_accepts_uppercase_hash(tmp_path):
    file_path = tmp_path / "benchmark.json"
    file_path.write_text("ATGC", encoding="utf-8")

    checksum = hashlib.sha256(b"ATGC").hexdigest().upper()

    assert verify_file_checksum(file_path, checksum) is True


@pytest.mark.parametrize(
    "invalid_checksum",
    ["", "abc", "z" * 64, "g" * 64],
)
def test_verify_file_checksum_rejects_invalid_hash_format(
    tmp_path,
    invalid_checksum,
):
    file_path = tmp_path / "benchmark.json"
    file_path.write_text("ATGC", encoding="utf-8")

    with pytest.raises(ValueError):
        verify_file_checksum(file_path, invalid_checksum)


def test_calculate_sha256_rejects_missing_file(tmp_path):
    file_path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        calculate_sha256(file_path)


def test_validate_provenance_accepts_valid_metadata():
    validate_provenance(valid_provenance())


def test_validate_provenance_rejects_non_object():
    with pytest.raises(ValueError, match="JSON object"):
        validate_provenance([])


def test_validate_provenance_rejects_missing_fields():
    with pytest.raises(ValueError, match="missing fields"):
        validate_provenance({"dataset_creator": "ishmael853"})


def test_validate_provenance_rejects_invalid_review_status():
    provenance = valid_provenance()
    provenance["review_status"] = []

    with pytest.raises(ValueError, match="review status"):
        validate_provenance(provenance)


def test_validate_provenance_requires_reviewer_for_independent_review():
    provenance = valid_provenance()
    provenance["review_status"] = "independently_reviewed"

    with pytest.raises(ValueError, match="identify a reviewer"):
        validate_provenance(provenance)


def test_validate_provenance_accepts_named_independent_reviewer():
    provenance = valid_provenance()
    provenance["review_status"] = "independently_reviewed"
    provenance["reviewer"] = "Independent scientific reviewer"

    validate_provenance(provenance)


def test_validate_manifest_accepts_valid_manifest():
    validate_manifest(valid_manifest())


def test_validate_manifest_rejects_non_object():
    with pytest.raises(ValueError, match="JSON object"):
        validate_manifest([])


def test_validate_manifest_rejects_unsupported_version():
    manifest = valid_manifest()
    manifest["manifest_version"] = "2.0"

    with pytest.raises(ValueError, match="version"):
        validate_manifest(manifest)


def test_validate_manifest_rejects_missing_dataset_fields():
    manifest = valid_manifest()
    del manifest["datasets"]["dna_gc_content"]["sha256"]

    with pytest.raises(ValueError, match="missing fields"):
        validate_manifest(manifest)


def test_validate_manifest_rejects_invalid_filename():
    manifest = valid_manifest()
    manifest["datasets"]["dna_gc_content"]["file"] = "../evaluation_dataset.json"

    with pytest.raises(ValueError, match="filename"):
        validate_manifest(manifest)


def test_validate_manifest_rejects_invalid_checksum():
    manifest = valid_manifest()
    manifest["datasets"]["dna_gc_content"]["sha256"] = "invalid"

    with pytest.raises(ValueError, match="SHA-256"):
        validate_manifest(manifest)


def test_load_benchmark_manifest_reads_and_validates_file(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(valid_manifest()), encoding="utf-8")

    manifest = load_benchmark_manifest(manifest_path)

    assert manifest["manifest_version"] == "1.0"


def test_load_benchmark_manifest_rejects_invalid_json(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{invalid json}", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        load_benchmark_manifest(manifest_path)


def test_verify_dataset_integrity_accepts_correct_dataset(tmp_path):
    dataset_path = tmp_path / "evaluation_dataset.json"
    dataset_path.write_text("ATGC", encoding="utf-8")

    manifest = valid_manifest()
    manifest["datasets"]["dna_gc_content"]["sha256"] = hashlib.sha256(
        b"ATGC"
    ).hexdigest()

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert (
        verify_dataset_integrity(
            "dna_gc_content",
            dataset_path,
            manifest_path,
        )
        is True
    )


def test_verify_dataset_integrity_rejects_modified_dataset(tmp_path):
    dataset_path = tmp_path / "evaluation_dataset.json"
    dataset_path.write_text("ATGC", encoding="utf-8")

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(valid_manifest()), encoding="utf-8")

    assert (
        verify_dataset_integrity(
            "dna_gc_content",
            dataset_path,
            manifest_path,
        )
        is False
    )


def test_verify_dataset_integrity_rejects_unknown_dataset(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(valid_manifest()), encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown benchmark dataset"):
        verify_dataset_integrity("unknown", manifest_path=manifest_path)


def test_project_dna_dataset_matches_manifest():
    assert verify_dataset_integrity("dna_gc_content") is True


def test_project_reasoning_dataset_matches_manifest():
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]

    assert (
        verify_dataset_integrity(
            "scientific_reasoning",
            project_root / "data" / "reasoning_evaluation_dataset.json",
        )
        is True
    )


@pytest.mark.parametrize(
    ("sequence", "expected"),
    [
        ("ATGC", 50.0),
        ("GGGCCC", 100.0),
        ("ATAT", 0.0),
        ("R", 50.0),
        ("Y", 50.0),
        ("S", 100.0),
        ("W", 0.0),
        ("K", 50.0),
        ("M", 50.0),
        ("B", 200 / 3),
        ("D", 100 / 3),
        ("H", 100 / 3),
        ("V", 200 / 3),
        ("N", 50.0),
        ("  atgc  ", 50.0),
    ],
)
def test_independent_gc_calculation_supports_iupac_sequences(
    sequence,
    expected,
):
    assert calculate_expected_gc_content_independently(sequence) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    "sequence",
    ["", "   ", "ATGX", "AT GC"],
)
def test_independent_gc_calculation_rejects_invalid_sequences(sequence):
    with pytest.raises(ValueError):
        calculate_expected_gc_content_independently(sequence)


def test_independent_gc_calculation_rejects_non_string():
    with pytest.raises(ValueError, match="must be a string"):
        calculate_expected_gc_content_independently(None)


def test_independent_scientific_validation_accepts_project_dataset():
    assert validate_dna_benchmark_science() is True


def test_independent_scientific_validation_rejects_incorrect_expected_value(
    tmp_path,
):
    dataset = {
        "test_cases": [
            {
                "id": "DNA-TEST-001",
                "sequence": "ATGC",
                "expected": 75.0,
            }
        ]
    }

    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

    with pytest.raises(ValueError, match="Scientific result mismatch"):
        validate_dna_benchmark_science(dataset_path)


def test_independent_scientific_validation_rejects_invalid_expected_exception(
    tmp_path,
):
    dataset = {
        "test_cases": [
            {
                "id": "DNA-TEST-002",
                "sequence": "ATGC",
                "expected_exception": "ValueError",
            }
        ]
    }

    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

    with pytest.raises(ValueError, match="but its sequence is valid"):
        validate_dna_benchmark_science(dataset_path)
