import json

import pytest

from src.bio_toolkit.integrated_evaluator import (
    _quality_band,
    _validate_weights,
    integrate_evaluation_reports,
)


@pytest.fixture
def sample_reports(tmp_path):
    code_report = {
        "candidate_reports": [
            {
                "evaluation_metadata": {"candidate": "Candidate A"},
                "summary": {
                    "total_tests": 10,
                    "passed": 8,
                    "failed": 2,
                    "score_percentage": 80.0,
                },
            },
            {
                "evaluation_metadata": {"candidate": "Candidate B"},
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

    candidates = {item["candidate"]: item for item in report["candidate_results"]}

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


def write_json(path, content):
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_rejects_invalid_json(tmp_path, sample_reports):
    code_path, reasoning_path = sample_reports
    code_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        integrate_evaluation_reports(code_path, reasoning_path)


def test_rejects_non_object_code_report(tmp_path, sample_reports):
    code_path, reasoning_path = sample_reports
    write_json(code_path, [])

    with pytest.raises(ValueError, match="Code benchmark report"):
        integrate_evaluation_reports(code_path, reasoning_path)


@pytest.mark.parametrize("candidates", [None, [], "invalid"])
def test_rejects_invalid_candidate_reports(sample_reports, candidates):
    code_path, reasoning_path = sample_reports
    report = read_json(code_path)
    report["candidate_reports"] = candidates
    write_json(code_path, report)

    with pytest.raises(ValueError, match="candidate_reports"):
        integrate_evaluation_reports(code_path, reasoning_path)


def test_rejects_non_object_candidate(sample_reports):
    code_path, reasoning_path = sample_reports
    report = read_json(code_path)
    report["candidate_reports"][0] = "invalid"
    write_json(code_path, report)

    with pytest.raises(ValueError, match="candidate report must be an object"):
        integrate_evaluation_reports(code_path, reasoning_path)


def test_rejects_candidate_without_valid_name(sample_reports):
    code_path, reasoning_path = sample_reports
    report = read_json(code_path)
    report["candidate_reports"][0]["evaluation_metadata"]["candidate"] = ""
    write_json(code_path, report)

    with pytest.raises(ValueError, match="valid name"):
        integrate_evaluation_reports(code_path, reasoning_path)


def test_rejects_duplicate_candidate_names(sample_reports):
    code_path, reasoning_path = sample_reports
    report = read_json(code_path)
    report["candidate_reports"][1]["evaluation_metadata"]["candidate"] = "Candidate A"
    write_json(code_path, report)

    with pytest.raises(ValueError, match="Duplicate candidate name"):
        integrate_evaluation_reports(code_path, reasoning_path)


@pytest.mark.parametrize(
    "score",
    [None, True, "80", float("nan"), float("inf"), -1, 101],
)
def test_rejects_invalid_code_scores(sample_reports, score):
    code_path, reasoning_path = sample_reports
    report = read_json(code_path)
    report["candidate_reports"][0]["summary"]["score_percentage"] = score
    write_json(code_path, report)

    with pytest.raises(ValueError):
        integrate_evaluation_reports(code_path, reasoning_path)


def test_rejects_non_object_reasoning_report(sample_reports):
    code_path, reasoning_path = sample_reports
    write_json(reasoning_path, [])

    with pytest.raises(ValueError, match="Reasoning report"):
        integrate_evaluation_reports(code_path, reasoning_path)


@pytest.mark.parametrize("cases", [None, "invalid"])
def test_rejects_invalid_reasoning_cases(sample_reports, cases):
    code_path, reasoning_path = sample_reports
    report = read_json(reasoning_path)
    report["cases"] = cases
    write_json(reasoning_path, report)

    with pytest.raises(ValueError, match="cases list"):
        integrate_evaluation_reports(code_path, reasoning_path)


def test_rejects_non_object_reasoning_case(sample_reports):
    code_path, reasoning_path = sample_reports
    report = read_json(reasoning_path)
    report["cases"][0] = "invalid"
    write_json(reasoning_path, report)

    with pytest.raises(ValueError, match="reasoning case must be an object"):
        integrate_evaluation_reports(code_path, reasoning_path)


def test_rejects_invalid_reasoning_case_id(sample_reports):
    code_path, reasoning_path = sample_reports
    report = read_json(reasoning_path)
    report["cases"][0]["case_id"] = ""
    write_json(reasoning_path, report)

    with pytest.raises(ValueError, match="valid case_id"):
        integrate_evaluation_reports(code_path, reasoning_path)


def test_rejects_missing_reasoning_evaluation(sample_reports):
    code_path, reasoning_path = sample_reports
    report = read_json(reasoning_path)
    report["cases"][0]["evaluation"] = None
    write_json(reasoning_path, report)

    with pytest.raises(ValueError, match="Missing evaluation"):
        integrate_evaluation_reports(code_path, reasoning_path)


@pytest.mark.parametrize(
    "errors",
    ["invalid", [123], None],
)
def test_rejects_invalid_reasoning_error_categories(sample_reports, errors):
    code_path, reasoning_path = sample_reports
    report = read_json(reasoning_path)
    report["cases"][0]["evaluation"]["error_categories"] = errors
    write_json(reasoning_path, report)

    with pytest.raises(ValueError, match="Invalid error categories"):
        integrate_evaluation_reports(code_path, reasoning_path)


def test_rejects_non_dictionary_mapping(sample_reports):
    code_path, reasoning_path = sample_reports

    with pytest.raises(ValueError, match="mapping must be a dictionary"):
        integrate_evaluation_reports(
            code_path,
            reasoning_path,
            candidate_reasoning_mapping=["Candidate A"],
        )


def test_rejects_empty_reasoning_mapping_list(sample_reports):
    code_path, reasoning_path = sample_reports

    with pytest.raises(ValueError, match="non-empty list"):
        integrate_evaluation_reports(
            code_path,
            reasoning_path,
            candidate_reasoning_mapping={"Candidate A": []},
        )


def test_rejects_non_list_reasoning_mapping(sample_reports):
    code_path, reasoning_path = sample_reports

    with pytest.raises(ValueError, match="non-empty list"):
        integrate_evaluation_reports(
            code_path,
            reasoning_path,
            candidate_reasoning_mapping={"Candidate A": "RE001"},
        )


@pytest.mark.parametrize(
    ("code_weight", "reasoning_weight"),
    [
        (True, 0.0),
        (0.5, False),
        (-0.1, 1.1),
        (float("nan"), 0.0),
        (float("inf"), 0.0),
    ],
)
def test_rejects_invalid_weights(
    sample_reports,
    code_weight,
    reasoning_weight,
):
    code_path, reasoning_path = sample_reports

    with pytest.raises(ValueError):
        integrate_evaluation_reports(
            code_path,
            reasoning_path,
            code_weight=code_weight,
            reasoning_weight=reasoning_weight,
        )


def test_handles_empty_reasoning_cases(sample_reports):
    code_path, reasoning_path = sample_reports
    report = read_json(reasoning_path)
    report["cases"] = []
    write_json(reasoning_path, report)

    result = integrate_evaluation_reports(code_path, reasoning_path)

    assert result["summary"]["reasoning_case_count"] == 0
    assert result["summary"]["reasoning_average_score"] is None
    assert result["leaderboards"]["scientific_reasoning"] == []
    assert result["error_analysis"]["total_error_occurrences"] == 0


def test_combined_quality_band_thresholds(sample_reports):
    code_path, reasoning_path = sample_reports
    code_report = read_json(code_path)
    reasoning_report = read_json(reasoning_path)

    # Set code and reasoning scores to exercise each quality band.
    code_report["candidate_reports"][0]["summary"]["score_percentage"] = 80
    code_report["candidate_reports"][1]["summary"]["score_percentage"] = 100

    reasoning_report["cases"][0]["evaluation"]["score_percentage"] = 100
    reasoning_report["cases"][1]["evaluation"]["score_percentage"] = 0

    write_json(code_path, code_report)
    write_json(reasoning_path, reasoning_report)

    result = integrate_evaluation_reports(
        code_path,
        reasoning_path,
        candidate_reasoning_mapping={
            "Candidate A": ["RE002"],
            "Candidate B": ["RE001"],
        },
    )

    candidates = {item["candidate"]: item for item in result["candidate_results"]}

    assert candidates["Candidate A"]["combined_quality_band"] == "poor"
    assert candidates["Candidate B"]["combined_quality_band"] == "excellent"


def test_rejects_both_weights_as_zero():
    with pytest.raises(ValueError, match="At least one weight"):
        _validate_weights(0.0, 0.0)


def test_poor_quality_band():
    assert _quality_band(59.99) == "poor"


def test_rejects_duplicate_case_ids_in_reasoning_report(sample_reports):
    code_path, reasoning_path = sample_reports

    reasoning_report = read_json(reasoning_path)
    duplicate_case = reasoning_report["cases"][0].copy()
    reasoning_report["cases"].append(duplicate_case)

    reasoning_path.write_text(
        json.dumps(reasoning_report),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate reasoning case ID"):
        integrate_evaluation_reports(code_path, reasoning_path)


def test_developing_quality_band():
    assert _quality_band(60) == "developing"
