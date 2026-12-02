import hashlib
import json
import math
import platform
import sys

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


PACKAGES = [
    "biopython",
    "numpy",
    "pandas",
    "scipy",
    "matplotlib"
]


def get_software_versions():
    """Collect versions of the main scientific Python dependencies."""

    versions = {}

    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not-installed"

    return versions


def calculate_file_hash(file_path):
    """Calculate the SHA-256 checksum of a file."""

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Input file does not exist: {file_path}"
        )

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def _json_default(value):
    """Convert common scientific Python values into JSON-compatible values."""

    if hasattr(value, "item"):
        return value.item()

    if isinstance(value, Path):
        return str(value)

    raise TypeError(
        f"Object of type {type(value).__name__} is not JSON serializable."
    )


def create_experiment_report(
    experiment_name,
    configuration,
    sequence_summary,
    statistical_results,
    input_file=None
):
    """
    Create a structured and traceable scientific experiment report.
    """

    if not isinstance(experiment_name, str) or not experiment_name.strip():
        raise ValueError("Experiment name cannot be empty.")

    if not isinstance(configuration, dict):
        raise ValueError("Configuration must be a dictionary.")

    if not isinstance(sequence_summary, dict):
        raise ValueError("Sequence summary must be a dictionary.")

    if not isinstance(statistical_results, dict):
        raise ValueError("Statistical results must be a dictionary.")

    input_metadata = None

    if input_file is not None:
        input_path = Path(input_file)

        input_metadata = {
            "file_name": input_path.name,
            "sha256": calculate_file_hash(input_path)
        }

    report = {
        "schema_version": "1.0",
        "experiment": {
            "name": experiment_name,
            "generated_at_utc": datetime.now(
                timezone.utc
            ).isoformat()
        },
        "metadata": {
            "python_version": sys.version.split()[0],
            "operating_system": platform.platform(),
            "software_versions": get_software_versions(),
            "random_seed": configuration.get("random_seed"),
            "input_data": input_metadata
        },
        "configuration": configuration,
        "sequence_analysis": sequence_summary,
        "statistical_analysis": statistical_results
    }

    # Validate that the report can be represented as strict JSON.
    json.dumps(
        report,
        default=_json_default,
        allow_nan=False
    )

    return report


def save_experiment_report(report, output_path):
    """Save a scientific experiment report as formatted JSON."""

    if not isinstance(report, dict):
        raise ValueError("Report must be a dictionary.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            default=_json_default,
            allow_nan=False
        )

    return output_path
