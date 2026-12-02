import json

import pytest

from src.bio_toolkit.dashboard import (
    build_dashboard_summary,
    generate_dashboard,
    plot_evaluation_dashboard,
    validate_integrated_report,
)


@pytest.fixture
def sample_report():
    return {
        "evaluation_suite": "Test Evaluation Suite",
        "summary": {
            "code_candidate_count": 2,
            "reasoning_case_count": 2,
            "candidates_with_combined_scores": 0,
            "candidates_without_linked_reasoning": 2,
        },
        "candidate_results": [
            {
                "candidate": "Reference",
                "code_score_percentage": 100.0,
                "code_tests": {
                    "passed": 10,
                    "failed": 0,
                    "total": 10,
                },
            },
            {
                "candidate": "Simulated candidate",
                "code_score_percentage": 60.0,
                "code_tests": {
                    "passed": 6,
                    "failed": 4,
                    "total": 10,
                },
            },
        ],
        "reasoning_assessments": [
            {
                "case_id": "RE001",
                "title": "Correct scientific interpretation",
                "reasoning_score_percentage": 90.0,
                "quality_band": "excellent",
            },
            {
                "case_id": "RE002",
                "title": "Incorrect scientific interpretation",
                "reasoning_score_percentage": 40.0,
                "quality_band": "poor",
            },
        ],
        "error_analysis": {
            "total_error_occurrences": 2,
            "error_category_counts": {
                "incorrect_calculation": 1,
                "unsupported_conclusion": 1,
            },
        },
        "evaluation_notice": "Illustrative test assessment.",
    }


def test_validate_integrated_report(sample_report):
    assert validate_integrated_report(sample_report) is True


def test_reject_non_dictionary_report():
    with pytest.raises(ValueError, match="dictionary"):
        validate_integrated_report([])


def test_reject_missing_report_fields():
    with pytest.raises(ValueError, match="missing"):
        validate_integrated_report({})


def test_reject_invalid_candidate_score(sample_report):
    sample_report["candidate_results"][0]["code_score_percentage"] = 120

    with pytest.raises(ValueError, match="between 0 and 100"):
        validate_integrated_report(sample_report)


def test_reject_invalid_reasoning_score(sample_report):
    sample_report["reasoning_assessments"][0][
        "reasoning_score_percentage"
    ] = -5

    with pytest.raises(ValueError, match="between 0 and 100"):
        validate_integrated_report(sample_report)


def test_build_dashboard_summary(sample_report):
    result = build_dashboard_summary(sample_report)

    assert result["metrics"]["code_candidate_count"] == 2
    assert result["metrics"]["reasoning_case_count"] == 2
    assert result["metrics"]["mean_code_accuracy_percentage"] == 80.0
    assert result["metrics"]["mean_reasoning_score_percentage"] == 65.0
    assert result["metrics"]["total_error_occurrences"] == 2


def test_dashboard_does_not_invent_combined_scores(sample_report):
    result = build_dashboard_summary(sample_report)

    assert result["metrics"]["candidates_with_combined_scores"] == 0
    assert result["metrics"]["candidates_without_linked_reasoning"] == 2


def test_plot_dashboard_creates_image(sample_report, tmp_path):
    output_path = tmp_path / "dashboard.png"

    result = plot_evaluation_dashboard(sample_report, output_path)

    assert result.exists()
    assert result.stat().st_size > 0


def test_generate_dashboard_creates_outputs(sample_report, tmp_path):
    report_path = tmp_path / "integrated_report.json"
    output_dir = tmp_path / "dashboard_outputs"

    report_path.write_text(
        json.dumps(sample_report),
        encoding="utf-8",
    )

    result = generate_dashboard(report_path, output_dir)

    assert result["dashboard_image"].exists()
    assert result["dashboard_report"].exists()

    saved_report = json.loads(
        result["dashboard_report"].read_text(encoding="utf-8")
    )

    assert saved_report["metrics"]["mean_code_accuracy_percentage"] == 80.0


def test_missing_integrated_report_raises_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        generate_dashboard(
            tmp_path / "missing.json",
            tmp_path / "outputs",
        )
