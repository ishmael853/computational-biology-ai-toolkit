import hashlib
import json

import pytest

from src.bio_toolkit.reporting import (
    calculate_file_hash,
    create_experiment_report,
    get_software_versions,
    save_experiment_report
)


def sample_report_arguments():
    return {
        "experiment_name": "DNA Sequence Statistical Experiment",
        "configuration": {
            "statistical_method": "mann_whitney",
            "random_seed": 42,
            "bootstrap_samples": 2000
        },
        "sequence_summary": {
            "total_sequences": 4,
            "average_gc_content": 66.67
        },
        "statistical_results": {
            "test": "Mann-Whitney U test",
            "p_value": 0.03,
            "effect_size": -0.75
        }
    }


def test_software_versions():
    versions = get_software_versions()

    assert "numpy" in versions
    assert "scipy" in versions
    assert "biopython" in versions


def test_file_hash(tmp_path):
    input_file = tmp_path / "sample.fasta"
    input_file.write_text(">test\nATGC\n", encoding="utf-8")

    expected = hashlib.sha256(
        input_file.read_bytes()
    ).hexdigest()

    assert calculate_file_hash(input_file) == expected


def test_missing_input_file():
    with pytest.raises(FileNotFoundError):
        calculate_file_hash("missing_file.fasta")


def test_create_experiment_report():
    arguments = sample_report_arguments()

    report = create_experiment_report(**arguments)

    assert report["schema_version"] == "1.0"
    assert report["experiment"]["name"] == arguments["experiment_name"]
    assert report["metadata"]["random_seed"] == 42
    assert report["sequence_analysis"]["total_sequences"] == 4
    assert report["statistical_analysis"]["p_value"] == 0.03


def test_report_contains_input_checksum(tmp_path):
    input_file = tmp_path / "sample.fasta"
    input_file.write_text(">test\nATGC\n", encoding="utf-8")

    arguments = sample_report_arguments()
    arguments["input_file"] = input_file

    report = create_experiment_report(**arguments)

    assert report["metadata"]["input_data"]["file_name"] == "sample.fasta"
    assert len(report["metadata"]["input_data"]["sha256"]) == 64


def test_save_and_reload_report(tmp_path):
    arguments = sample_report_arguments()
    report = create_experiment_report(**arguments)

    output_file = tmp_path / "reports" / "experiment.json"

    saved_path = save_experiment_report(report, output_file)

    assert saved_path.exists()

    with saved_path.open(encoding="utf-8") as file:
        loaded_report = json.load(file)

    assert loaded_report["experiment"]["name"] == (
        arguments["experiment_name"]
    )


def test_empty_experiment_name():
    arguments = sample_report_arguments()
    arguments["experiment_name"] = ""

    with pytest.raises(ValueError):
        create_experiment_report(**arguments)


def test_invalid_configuration():
    arguments = sample_report_arguments()
    arguments["configuration"] = []

    with pytest.raises(ValueError):
        create_experiment_report(**arguments)


def test_non_finite_values_are_rejected():
    arguments = sample_report_arguments()
    arguments["statistical_results"]["p_value"] = float("nan")

    with pytest.raises(ValueError):
        create_experiment_report(**arguments)
