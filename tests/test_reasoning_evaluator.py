import json

import pytest

from src.bio_toolkit.reasoning_evaluator import (
    RUBRIC_WEIGHTS,
    _quality_band,
    evaluate_reasoning_dataset,
    evaluate_reasoning_dataset_file,
    evaluate_response,
    load_reasoning_dataset,
    validate_reasoning_dataset,
)

VALID_SCORES = {
    "scientific_correctness": 5,
    "reasoning_quality": 5,
    "completeness": 4,
    "reproducibility": 5,
}


def test_rubric_weights_total_100_percent():
    assert sum(RUBRIC_WEIGHTS.values()) == pytest.approx(1.0)


def test_evaluates_weighted_score_correctly():
    result = evaluate_response(VALID_SCORES)

    assert result["score_percentage"] == 96.0
    assert result["quality_band"] == "excellent"


def test_returns_all_rubric_dimensions():
    result = evaluate_response(VALID_SCORES)

    assert set(result["dimension_results"]) == set(RUBRIC_WEIGHTS)


def test_calculates_weighted_contributions():
    result = evaluate_response(VALID_SCORES)

    assert (
        result["dimension_results"]["scientific_correctness"]["weighted_contribution"]
        == 40.0
    )

    assert result["dimension_results"]["completeness"]["weighted_contribution"] == 16.0


def test_classifies_error_categories():
    errors = ["incorrect_calculation", "unsupported_conclusion"]

    result = evaluate_response(VALID_SCORES, error_categories=errors)

    assert result["error_categories"] == errors
    assert result["error_count"] == 2


def test_rejects_missing_rubric_dimension():
    scores = VALID_SCORES.copy()
    del scores["completeness"]

    with pytest.raises(ValueError, match="Missing rubric dimensions"):
        evaluate_response(scores)


def test_rejects_unknown_rubric_dimension():
    scores = VALID_SCORES.copy()
    scores["presentation"] = 4

    with pytest.raises(ValueError, match="Unknown rubric dimensions"):
        evaluate_response(scores)


@pytest.mark.parametrize("invalid_score", [-1, 5.1])
def test_rejects_scores_outside_range(invalid_score):
    scores = VALID_SCORES.copy()
    scores["scientific_correctness"] = invalid_score

    with pytest.raises(ValueError):
        evaluate_response(scores)


def test_rejects_boolean_score():
    scores = VALID_SCORES.copy()
    scores["scientific_correctness"] = True

    with pytest.raises(TypeError):
        evaluate_response(scores)


def test_rejects_unknown_error_category():
    with pytest.raises(ValueError, match="Unknown error categories"):
        evaluate_response(
            VALID_SCORES,
            error_categories=["made_up_error"],
        )


def test_rejects_duplicate_error_categories():
    with pytest.raises(ValueError, match="must not contain duplicates"):
        evaluate_response(
            VALID_SCORES,
            error_categories=["incorrect_calculation"] * 2,
        )


def test_rejects_non_string_notes():
    with pytest.raises(TypeError, match="notes must be a string"):
        evaluate_response(VALID_SCORES, notes=123)


def test_dataset_contains_unique_case_ids():
    dataset = {
        "schema_version": "1.0",
        "cases": [
            {
                "case_id": "RE001",
                "title": "First case",
                "response_summary": "First response",
                "assessment": {
                    "scores": VALID_SCORES,
                    "error_categories": [],
                    "notes": "",
                },
            },
            {
                "case_id": "RE001",
                "title": "Duplicate case",
                "response_summary": "Second response",
                "assessment": {
                    "scores": VALID_SCORES,
                    "error_categories": [],
                    "notes": "",
                },
            },
        ],
    }

    with pytest.raises(ValueError, match="Duplicate case_id"):
        validate_reasoning_dataset(dataset)


def test_loads_and_evaluates_dataset_file(tmp_path):
    dataset = {
        "schema_version": "1.0",
        "cases": [
            {
                "case_id": "RE001",
                "title": "Example",
                "response_summary": "A sample scientific response.",
                "assessment": {
                    "scores": VALID_SCORES,
                    "error_categories": [],
                    "notes": "Example assessment.",
                },
            }
        ],
    }

    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

    loaded = load_reasoning_dataset(dataset_path)
    report = evaluate_reasoning_dataset(loaded)

    assert len(loaded["cases"]) == 1
    assert report["case_count"] == 1
    assert report["average_score_percentage"] == 96.0


def test_evaluates_project_reasoning_dataset():
    report = evaluate_reasoning_dataset_file("data/reasoning_evaluation_dataset.json")

    assert report["case_count"] == 3
    assert report["average_score_percentage"] == pytest.approx(64.33)
    assert report["cases"][0]["evaluation"]["quality_band"] == "excellent"


def test_rejects_missing_dataset_file(tmp_path):
    missing_path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        load_reasoning_dataset(missing_path)


def test_rejects_empty_dataset():
    dataset = {"schema_version": "1.0", "cases": []}

    with pytest.raises(ValueError, match="non-empty cases list"):
        validate_reasoning_dataset(dataset)


def test_saves_reasoning_report_as_json(tmp_path):
    from src.bio_toolkit.reasoning_evaluator import save_reasoning_report

    report = evaluate_reasoning_dataset_file("data/reasoning_evaluation_dataset.json")
    output_path = tmp_path / "reasoning_report.json"

    saved_path = save_reasoning_report(report, output_path)

    assert saved_path == output_path
    assert output_path.is_file()

    with output_path.open("r", encoding="utf-8") as file:
        loaded_report = json.load(file)

    assert loaded_report["case_count"] == 3
    assert loaded_report["average_score_percentage"] == 64.33


def test_creates_output_directory_when_missing(tmp_path):
    from src.bio_toolkit.reasoning_evaluator import save_reasoning_report

    report = evaluate_reasoning_dataset_file("data/reasoning_evaluation_dataset.json")
    output_path = tmp_path / "new_folder" / "reports" / "report.json"

    save_reasoning_report(report, output_path)

    assert output_path.is_file()


def test_rejects_malformed_reasoning_report(tmp_path):
    from src.bio_toolkit.reasoning_evaluator import save_reasoning_report

    malformed_report = {
        "report_version": "1.0",
        "rubric_version": "1.0",
        "case_count": 2,
        "average_score_percentage": 64.33,
        "cases": [],
    }

    with pytest.raises(ValueError, match="case_count must match"):
        save_reasoning_report(malformed_report, tmp_path / "invalid_report.json")


def test_rejects_non_dictionary_scores():
    with pytest.raises(TypeError, match="scores must be a dictionary"):
        evaluate_response([])


def test_rejects_non_list_error_categories():
    with pytest.raises(TypeError, match="error_categories must be a list"):
        evaluate_response(VALID_SCORES, error_categories="incorrect_calculation")


def test_rejects_non_dictionary_dataset():
    with pytest.raises(TypeError, match="Dataset must be a dictionary"):
        validate_reasoning_dataset([])


def test_rejects_unsupported_dataset_schema():
    dataset = {"schema_version": "2.0", "cases": []}

    with pytest.raises(ValueError, match="Unsupported or missing"):
        validate_reasoning_dataset(dataset)


def test_rejects_missing_dataset_schema():
    dataset = {"cases": [{"case_id": "RE001"}]}

    with pytest.raises(ValueError, match="Unsupported or missing"):
        validate_reasoning_dataset(dataset)


def test_rejects_non_list_dataset_cases():
    dataset = {"schema_version": "1.0", "cases": "invalid"}

    with pytest.raises(ValueError, match="non-empty cases list"):
        validate_reasoning_dataset(dataset)


def test_rejects_non_dictionary_case():
    dataset = {"schema_version": "1.0", "cases": ["invalid"]}

    with pytest.raises(TypeError, match="must be a dictionary"):
        validate_reasoning_dataset(dataset)


def test_rejects_missing_case_field():
    dataset = {
        "schema_version": "1.0",
        "cases": [
            {
                "case_id": "RE001",
                "title": "Example",
                "assessment": {"scores": VALID_SCORES},
            }
        ],
    }

    with pytest.raises(ValueError, match="response_summary"):
        validate_reasoning_dataset(dataset)


def test_rejects_empty_case_id():
    dataset = {
        "schema_version": "1.0",
        "cases": [
            {
                "case_id": " ",
                "title": "Example",
                "response_summary": "Example response",
                "assessment": {"scores": VALID_SCORES},
            }
        ],
    }

    with pytest.raises(ValueError, match="non-empty string"):
        validate_reasoning_dataset(dataset)


def test_rejects_empty_case_title():
    dataset = {
        "schema_version": "1.0",
        "cases": [
            {
                "case_id": "RE001",
                "title": " ",
                "response_summary": "Example response",
                "assessment": {"scores": VALID_SCORES},
            }
        ],
    }

    with pytest.raises(ValueError, match="title must be a non-empty string"):
        validate_reasoning_dataset(dataset)


def test_rejects_non_string_response_summary():
    dataset = {
        "schema_version": "1.0",
        "cases": [
            {
                "case_id": "RE001",
                "title": "Example",
                "response_summary": 123,
                "assessment": {"scores": VALID_SCORES},
            }
        ],
    }

    with pytest.raises(TypeError, match="response_summary must be a string"):
        validate_reasoning_dataset(dataset)


def test_rejects_non_dictionary_assessment():
    dataset = {
        "schema_version": "1.0",
        "cases": [
            {
                "case_id": "RE001",
                "title": "Example",
                "response_summary": "Example response",
                "assessment": [],
            }
        ],
    }

    with pytest.raises(TypeError, match="assessment must be a dictionary"):
        validate_reasoning_dataset(dataset)


def test_rejects_malformed_json_dataset(tmp_path):
    dataset_path = tmp_path / "malformed.json"
    dataset_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        load_reasoning_dataset(dataset_path)


def test_save_rejects_non_dictionary_report(tmp_path):
    from src.bio_toolkit.reasoning_evaluator import save_reasoning_report

    with pytest.raises(TypeError, match="report must be a dictionary"):
        save_reasoning_report([], tmp_path / "report.json")


def test_save_rejects_missing_report_fields(tmp_path):
    from src.bio_toolkit.reasoning_evaluator import save_reasoning_report

    with pytest.raises(ValueError, match="Report is missing fields"):
        save_reasoning_report({}, tmp_path / "report.json")


def test_save_rejects_non_list_cases(tmp_path):
    from src.bio_toolkit.reasoning_evaluator import save_reasoning_report

    report = {
        "report_version": "1.0",
        "rubric_version": "1.0",
        "case_count": 0,
        "average_score_percentage": 0,
        "cases": "invalid",
    }

    with pytest.raises(TypeError, match="cases must be a list"):
        save_reasoning_report(report, tmp_path / "report.json")


@pytest.mark.parametrize("invalid_count", [True, 1, -1])
def test_save_rejects_invalid_case_count(tmp_path, invalid_count):
    from src.bio_toolkit.reasoning_evaluator import save_reasoning_report

    report = {
        "report_version": "1.0",
        "rubric_version": "1.0",
        "case_count": invalid_count,
        "average_score_percentage": 50,
        "cases": [],
    }

    with pytest.raises(ValueError, match="case_count must match"):
        save_reasoning_report(report, tmp_path / "report.json")


@pytest.mark.parametrize("invalid_average", [True, "50", -1, 101])
def test_save_rejects_invalid_average_score(tmp_path, invalid_average):
    from src.bio_toolkit.reasoning_evaluator import save_reasoning_report

    report = {
        "report_version": "1.0",
        "rubric_version": "1.0",
        "case_count": 0,
        "average_score_percentage": invalid_average,
        "cases": [],
    }

    with pytest.raises(ValueError, match="average_score_percentage"):
        save_reasoning_report(report, tmp_path / "report.json")


def test_quality_band_fallback():
    assert _quality_band(-1) == "poor"
