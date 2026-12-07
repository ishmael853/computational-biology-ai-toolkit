"""
Scientific benchmark integrity and provenance verification.

Provides utilities for verifying benchmark files, validating provenance
metadata, and independently checking scientific reference values.
"""

import json
import math
from pathlib import Path
from typing import Any

from bio_toolkit.reporting import calculate_file_hash

PACKAGE_DATA_DIRECTORY = Path(__file__).resolve().parent / "data"
MANIFEST_PATH = PACKAGE_DATA_DIRECTORY / "benchmark_manifest.json"

IUPAC_NUCLEOTIDE_SETS = {
    "A": frozenset("A"),
    "C": frozenset("C"),
    "G": frozenset("G"),
    "T": frozenset("T"),
    "R": frozenset("AG"),
    "Y": frozenset("CT"),
    "S": frozenset("GC"),
    "W": frozenset("AT"),
    "K": frozenset("GT"),
    "M": frozenset("AC"),
    "B": frozenset("CGT"),
    "D": frozenset("AGT"),
    "H": frozenset("ACT"),
    "V": frozenset("ACG"),
    "N": frozenset("ACGT"),
}


def calculate_sha256(file_path: Path) -> str:
    """Calculate the SHA-256 checksum of a benchmark file."""

    return calculate_file_hash(file_path)


def verify_file_checksum(file_path: Path, expected_checksum: str) -> bool:
    """Verify a file against an expected SHA-256 checksum."""

    if not isinstance(expected_checksum, str) or len(expected_checksum) != 64:
        raise ValueError("Expected checksum must be a 64-character SHA-256 hash.")

    if any(
        character not in "0123456789abcdef" for character in expected_checksum.lower()
    ):
        raise ValueError("Expected checksum must contain hexadecimal characters only.")

    actual_checksum = calculate_sha256(file_path)

    return actual_checksum == expected_checksum.lower()


def calculate_expected_gc_content_independently(sequence: str) -> float:
    """
    Independently calculate expected GC content from IUPAC nucleotide sets.

    Each ambiguous nucleotide contributes the proportion of represented
    nucleotides that are G or C, assuming equal probability.
    """

    if not isinstance(sequence, str):
        raise ValueError("DNA sequence must be a string.")

    normalized_sequence = sequence.upper().strip()

    if not normalized_sequence:
        raise ValueError("DNA sequence cannot be empty.")

    invalid_symbols = set(normalized_sequence) - set(IUPAC_NUCLEOTIDE_SETS)

    if invalid_symbols:
        raise ValueError(
            "DNA sequence contains invalid symbols: "
            f"{', '.join(sorted(invalid_symbols))}"
        )

    gc_fraction = sum(
        len(IUPAC_NUCLEOTIDE_SETS[nucleotide] & {"G", "C"})
        / len(IUPAC_NUCLEOTIDE_SETS[nucleotide])
        for nucleotide in normalized_sequence
    )

    return (gc_fraction / len(normalized_sequence)) * 100


def validate_dna_benchmark_science(dataset_path: Path | None = None) -> bool:
    """
    Independently validate every expected result in the DNA benchmark.

    Numeric expected values are checked against an independent IUPAC-based
    calculation. Expected ValueError cases must also raise ValueError.
    """

    path = (
        Path(dataset_path)
        if dataset_path is not None
        else PACKAGE_DATA_DIRECTORY / "evaluation_dataset.json"
    )

    with path.open("r", encoding="utf-8-sig") as file:
        dataset = json.load(file)

    if not isinstance(dataset, dict):
        raise ValueError("DNA benchmark must be a JSON object.")

    cases = dataset.get("test_cases")

    if not isinstance(cases, list) or not cases:
        raise ValueError("DNA benchmark must contain test cases.")

    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Every DNA benchmark case must be a JSON object.")

        case_id = case.get("id", "<unknown>")
        sequence = case.get("sequence")

        if not isinstance(sequence, str):
            raise ValueError(
                f"Benchmark case {case_id} must contain a string sequence."
            )

        if "expected_exception" in case:
            if case["expected_exception"] != "ValueError":
                raise ValueError(
                    f"Unsupported expected exception in benchmark case {case_id}."
                )

            try:
                calculate_expected_gc_content_independently(sequence)
            except ValueError:
                continue

            raise ValueError(
                f"Benchmark case {case_id} expects ValueError, "
                "but its sequence is valid."
            )

        if "expected" not in case:
            raise ValueError(f"Benchmark case {case_id} has no expected outcome.")

        expected = case["expected"]

        if isinstance(expected, bool) or not isinstance(expected, (int, float)):
            raise ValueError(
                f"Benchmark case {case_id} must have a numeric expected value."
            )

        try:
            actual = calculate_expected_gc_content_independently(sequence)
        except ValueError as error:
            raise ValueError(
                f"Benchmark case {case_id} contains an invalid sequence "
                "but expects a numeric result."
            ) from error

        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                f"Scientific result mismatch in {case_id}: "
                f"expected {expected}, independently calculated {actual}."
            )

    return True


def validate_provenance(provenance: Any) -> None:
    """Validate the governance metadata associated with a benchmark dataset."""

    required_fields = {
        "dataset_creator",
        "source_references",
        "methodology",
        "review_status",
        "reviewer",
    }

    if not isinstance(provenance, dict):
        raise ValueError("Provenance metadata must be a JSON object.")

    missing_fields = required_fields - set(provenance)

    if missing_fields:
        raise ValueError(
            f"Provenance is missing fields: {', '.join(sorted(missing_fields))}"
        )

    if (
        not isinstance(provenance["dataset_creator"], str)
        or not provenance["dataset_creator"].strip()
    ):
        raise ValueError("Dataset creator must be a non-empty string.")

    if (
        not isinstance(provenance["source_references"], list)
        or not provenance["source_references"]
        or any(
            not isinstance(reference, str) or not reference.strip()
            for reference in provenance["source_references"]
        )
    ):
        raise ValueError("Source references must be a non-empty list of strings.")

    if (
        not isinstance(provenance["methodology"], str)
        or not provenance["methodology"].strip()
    ):
        raise ValueError("Methodology must be a non-empty string.")

    review_status = provenance["review_status"]

    if not isinstance(review_status, str) or review_status not in {
        "pending",
        "independently_reviewed",
        "not_independently_reviewed",
    }:
        raise ValueError("Unsupported benchmark review status.")

    reviewer = provenance["reviewer"]

    if reviewer is not None and (not isinstance(reviewer, str) or not reviewer.strip()):
        raise ValueError("Reviewer must be a non-empty string or null.")

    if review_status == "independently_reviewed" and reviewer is None:
        raise ValueError("Independently reviewed datasets must identify a reviewer.")


def validate_manifest(manifest: Any) -> None:
    """Validate the structure and governance metadata of a benchmark manifest."""

    if not isinstance(manifest, dict):
        raise ValueError("Benchmark manifest must be a JSON object.")

    if manifest.get("manifest_version") != "1.0":
        raise ValueError("Unsupported benchmark manifest version.")

    maintainer = manifest.get("maintainer")

    if not isinstance(maintainer, str) or not maintainer.strip():
        raise ValueError("Manifest maintainer must be a non-empty string.")

    datasets = manifest.get("datasets")

    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("Manifest must contain at least one dataset.")

    required_fields = {"file", "dataset_version", "sha256", "provenance"}

    for dataset_key, record in datasets.items():
        if not isinstance(dataset_key, str) or not dataset_key.strip():
            raise ValueError("Dataset manifest keys must be non-empty strings.")

        if not isinstance(record, dict):
            raise ValueError(f"Manifest record {dataset_key} must be an object.")

        missing_fields = required_fields - set(record)

        if missing_fields:
            raise ValueError(
                f"Manifest record {dataset_key} is missing fields: "
                f"{', '.join(sorted(missing_fields))}"
            )

        filename = record["file"]

        if (
            not isinstance(filename, str)
            or not filename.strip()
            or Path(filename).name != filename
        ):
            raise ValueError(
                f"Invalid dataset filename in manifest record {dataset_key}."
            )

        version = record["dataset_version"]

        if not isinstance(version, str) or not version.strip():
            raise ValueError(
                f"Invalid dataset version in manifest record {dataset_key}."
            )

        checksum = record["sha256"]

        if (
            not isinstance(checksum, str)
            or len(checksum) != 64
            or any(
                character not in "0123456789abcdef" for character in checksum.lower()
            )
        ):
            raise ValueError(
                f"Invalid SHA-256 checksum in manifest record {dataset_key}."
            )

        validate_provenance(record["provenance"])


def load_benchmark_manifest(
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Load and validate the benchmark manifest."""

    path = Path(manifest_path) if manifest_path is not None else MANIFEST_PATH

    with path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    validate_manifest(manifest)

    return manifest


def verify_dataset_integrity(
    dataset_key: str,
    dataset_path: Path | None = None,
    manifest_path: Path | None = None,
) -> bool:
    """Verify a benchmark dataset against its manifest checksum."""

    manifest = load_benchmark_manifest(manifest_path)
    datasets = manifest["datasets"]

    if dataset_key not in datasets:
        raise ValueError(f"Unknown benchmark dataset: {dataset_key}")

    record = datasets[dataset_key]

    path = (
        Path(dataset_path)
        if dataset_path is not None
        else PACKAGE_DATA_DIRECTORY / record["file"]
    )

    return verify_file_checksum(path, record["sha256"])
