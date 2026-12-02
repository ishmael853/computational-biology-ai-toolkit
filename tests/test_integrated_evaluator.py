import json

import pytest

from src.bio_toolkit.integrated_evaluator import (
    integrate_evaluation_reports,
)


@pytest.fixture
def sample_reports(tmp_path):
    code_report = {
        "candidate_reports": [
            {
                "evaluation_metadata": {
                    "candidate": "Candidate A"
                },
                "summary": {
                    "total_tests": 10,
                    "passed": 8,
                    "failed": 2,
                    "score_percentage": 80.0,
                },
            },
            {
                "evaluation_metadata": {
                    "candidate": "Candidate B"
                },
                "summary": {
                    "total_tests": 10,
                    "passed": 10,
                    "failed": 0,
                    "score_percentage": 100.0,
                },
            },
        ]
    }

    reasoning_report = {
        "cases": [
            {
                "case_id": "RE001",
                "title": "Correct scientific interpretation",
                "evaluation": {
                    "score_percentage": 90.0,
                    "quality_band": "excellent",
                    "error_categories": [],
                },
            },
            {
                "case_id": "RE002",
                "title": "Incorrect scientific calculation",
                "evaluation": {
                    "score_percentage": 40.0,
                    "quality_band": "poor",
                    "error_categories": [
                        "incorrect_calculation",
                        "unsupported_conclusion",
                    ],
                },
            },
        ]
    }

    code_path = tmp_path / "code_report.json"
    reasoning_path = tmp_path / "reasoning_report.json"

    code_path.write_text(json.dumps(code_report), encoding="utf-8")
    reasoning_path.write_text(json.dumps(reasoning_report), encoding="utf-8")

    return code_path, reasoning_path


def test_integrates_reports_without_inventing_matches(sample_reports):
    code_path, reasoning_path = sample_reports

    report = integrate_evaluation_reports(
        code_path,
        reasoning_path,
    )

    assert report["summary"]["code_candidate_count"] == 2
    assert report["summary"]["reasoning_case_count"] == 2
    assert report["summary"]["candidates_with_combined_scores"] == 0
    assert report["summary"]["candidates_without_linked_reasoning"] == 2

    for candidate in report["candidate_results"]:
        assert candidate["combined_quality_score"] is None
        assert candidate["reasoning_score_percentage"] is None


def test_preserves_code_scores(sample_reports):
    code_path, reasoning_path = sample_reports

    report = integrate_evaluation_reports(
        code_path,
        reasoning_path,
    )

    scores = {
        item["candidate"]: item["code_score_percentage"]
        for item in report["candidate_results"]
    }

    assert scores == {
        "Candidate A": 80.0,
        "Candidate B": 100.0,
    }


def test_calculates_combined_score_with_explicit_mapping(sample_reports):
    code_path, reasoning_path = sample_reports

    report = integrate_evaluation_reports(
        code_path,
        reasoning_path,
        candidate_reasoning_mapping={
            "Candidate A": ["RE001"],
            "Candidate B": ["RE002"],
        },
    )

    candidates = {
        item["candidate"]: item
        for item in report["candidate_results"]
    }

    assert candidates["Candidate A"]["combined_quality_score"] == 84.0
    assert candidates["Candidate B"]["combined_quality_score"] == 76.0
    assert candidates["Candidate A"]["combined_rank"] == 1
    assert candidates["Candidate B"]["combined_rank"] == 2


def test_uses_configured_weights(sample_reports):
    code_path, reasoning_path = sample_reports

    report = integrate_evaluation_reports(
        code_path,
        reasoning_path,
        candidate_reasoning_mapping={
            "Candidate A": ["RE001"],
        },
        code_weight=0.5,
        reasoning_weight=0.5,
    )

    candidate = report["candidate_results"][0]

    assert candidate["combined_quality_score"] == 85.0


def test_aggregates_reasoning_errors(sample_reports):
    code_path, reasoning_path = sample_reports

    report = integrate_evaluation_reports(
        code_path,
        reasoning_path,
    )

    errors = report["error_analysis"]["error_category_counts"]

    assert errors == {
        "incorrect_calculation": 1,
        "unsupported_conclusion": 1,
    }


def test_saves_integrated_report(sample_reports, tmp_path):
    code_path, reasoning_path = sample_reports
    output_path = tmp_path / "reports" / "integrated.json"

    report = integrate_evaluation_reports(
        code_path,
        reasoning_path,
        output_path=output_path,
    )

    assert output_path.exists()

    saved = json.loads(output_path.read_text(encoding="utf-8"))

    assert saved["report_version"] == "1.0"
    assert saved["summary"] == report["summary"]


def test_rejects_weights_that_do_not_add_to_one(sample_reports):
    code_path, reasoning_path = sample_reports

    with pytest.raises(ValueError, match="add up to 1.0"):
        integrate_evaluation_reports(
            code_path,
            reasoning_path,
            code_weight=0.7,
            reasoning_weight=0.4,
        )


def test_rejects_unknown_candidate_mapping(sample_reports):
    code_path, reasoning_path = sample_reports

    with pytest.raises(ValueError, match="Unknown candidate"):
        integrate_evaluation_reports(
            code_path,
            reasoning_path,
            candidate_reasoning_mapping={
                "Unknown Candidate": ["RE001"],
            },
        )


def test_rejects_unknown_reasoning_case(sample_reports):
    code_path, reasoning_path = sample_reports

    with pytest.raises(ValueError, match="Unknown reasoning case IDs"):
        integrate_evaluation_reports(
            code_path,
            reasoning_path,
            candidate_reasoning_mapping={
                "Candidate A": ["RE999"],
            },
        )


def test_rejects_duplicate_reasoning_case_ids(sample_reports):
    code_path, reasoning_path = sample_reports

    mapping = {
        "Candidate A": ["RE001", "RE001"],
    }

    with pytest.raises(ValueError, match="Duplicate reasoning case mapping"):
        integrate_evaluation_reports(
            code_path,
            reasoning_path,
            candidate_reasoning_mapping=mapping,
        )


def test_rejects_missing_report_file(tmp_path):
    missing = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        integrate_evaluation_reports(
            missing,
            missing,
        )


def test_reasoning_average_is_calculated(sample_reports):
    code_path, reasoning_path = sample_reports

    report = integrate_evaluation_reports(
        code_path,
        reasoning_path,
    )

    assert report["summary"]["reasoning_average_score"] == 65.0
