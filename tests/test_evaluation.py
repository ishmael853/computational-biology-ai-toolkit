import json
from pathlib import Path

import pytest

from src.bio_toolkit.ai_candidate import calculate_gc_content
from src.bio_toolkit.ai_candidate_iupac import calculate_gc_content_iupac
from src.bio_toolkit.benchmark_dataset import (
    load_evaluation_dataset,
)
from src.bio_toolkit.evaluation import TEST_CASES, evaluate_candidate
from src.bio_toolkit.reference import calculate_gc_content_reference


def test_reference_implementation():
    assert calculate_gc_content_reference("ATGC") == 50.0


def test_reference_supports_iupac_ambiguity():
    assert calculate_gc_content_reference("ATGR") == 37.5
    assert calculate_gc_content_reference("NNNN") == 50.0


def test_reference_rejects_invalid_sequence():
    with pytest.raises(ValueError):
        calculate_gc_content_reference("ATGX")


def test_reference_rejects_empty_sequence():
    with pytest.raises(ValueError):
        calculate_gc_content_reference("")


def test_evaluator_passes_correct_reference_implementation():
    report = evaluate_candidate(calculate_gc_content_reference)

    assert report["summary"]["total_tests"] == len(TEST_CASES)
    assert report["summary"]["passed"] == len(TEST_CASES)
    assert report["summary"]["failed"] == 0
    assert report["summary"]["score_percentage"] == 100.0


def test_evaluator_detects_flawed_candidate():
    report = evaluate_candidate(calculate_gc_content)

    assert report["summary"]["failed"] > 0
    assert report["summary"]["score_percentage"] < 100.0


def test_iupac_candidate_passes_all_cases():
    report = evaluate_candidate(calculate_gc_content_iupac)

    assert report["summary"]["total_tests"] == len(TEST_CASES)
    assert report["summary"]["passed"] == len(TEST_CASES)
    assert report["summary"]["failed"] == 0
    assert report["summary"]["score_percentage"] == 100.0


def test_evaluator_returns_individual_test_results():
    report = evaluate_candidate(calculate_gc_content)

    assert len(report["test_results"]) == len(TEST_CASES)

    for result in report["test_results"]:
        assert "test_id" in result
        assert "test_name" in result
        assert "description" in result
        assert "category" in result
        assert "difficulty" in result
        assert "passed" in result
        assert "expected" in result
        assert "actual" in result
        assert "error" in result


def test_evaluator_returns_category_scores():
    report = evaluate_candidate(calculate_gc_content_iupac)

    assert report["category_scores"]["typical_input"]["score_percentage"] == 100.0
    assert report["category_scores"]["ambiguity_support"]["score_percentage"] == 100.0
    assert report["category_scores"]["input_validation"]["score_percentage"] == 100.0


def test_evaluator_returns_difficulty_scores():
    report = evaluate_candidate(calculate_gc_content_iupac)

    assert set(report["difficulty_scores"]) == {
        "beginner",
        "intermediate",
        "advanced",
    }

    for score in report["difficulty_scores"].values():
        assert score["score_percentage"] == 100.0


def test_evaluator_returns_reliability_metrics():
    report = evaluate_candidate(calculate_gc_content_iupac)

    assert report["reliability_metrics"]["typical_input_accuracy"] == 100.0
    assert report["reliability_metrics"]["robustness_score"] == 100.0
    assert report["reliability_metrics"]["input_validation_score"] == 100.0


def test_structured_dataset_contains_unique_ids():
    dataset = load_evaluation_dataset()
    cases = dataset["test_cases"]

    identifiers = [case["id"] for case in cases]

    assert len(cases) == 15
    assert len(identifiers) == len(set(identifiers))


def test_evaluator_rejects_non_callable_candidate():
    with pytest.raises(TypeError):
        evaluate_candidate("not a function")


def write_dataset(tmp_path: Path, content: object) -> Path:
    """Write temporary JSON dataset content for testing."""
    dataset_path = tmp_path / "test_dataset.json"
    dataset_path.write_text(
        json.dumps(content),
        encoding="utf-8",
    )
    return dataset_path


def valid_test_case() -> dict:
    """Return a valid benchmark test case."""
    return {
        "id": "TEST001",
        "name": "Balanced DNA",
        "description": "A balanced DNA sequence.",
        "category": "typical_input",
        "difficulty": "beginner",
        "sequence": "ATGC",
        "expected": 50.0,
    }


def test_rejects_non_object_dataset(tmp_path):
    path = write_dataset(tmp_path, ["invalid"])
    with pytest.raises(ValueError, match="JSON object"):
        load_evaluation_dataset(path)


def test_rejects_missing_test_cases(tmp_path):
    path = write_dataset(tmp_path, {})
    with pytest.raises(ValueError, match="at least one test case"):
        load_evaluation_dataset(path)


def test_rejects_empty_test_cases(tmp_path):
    path = write_dataset(tmp_path, {"test_cases": []})
    with pytest.raises(ValueError, match="at least one test case"):
        load_evaluation_dataset(path)


def test_rejects_non_list_test_cases(tmp_path):
    path = write_dataset(tmp_path, {"test_cases": "invalid"})
    with pytest.raises(ValueError, match="at least one test case"):
        load_evaluation_dataset(path)


def test_rejects_non_object_test_case(tmp_path):
    path = write_dataset(tmp_path, {"test_cases": ["invalid"]})
    with pytest.raises(ValueError, match="JSON object"):
        load_evaluation_dataset(path)


def test_rejects_missing_required_field(tmp_path):
    case = valid_test_case()
    del case["description"]
    path = write_dataset(tmp_path, {"test_cases": [case]})

    with pytest.raises(ValueError, match="missing fields"):
        load_evaluation_dataset(path)


def test_rejects_empty_test_case_id(tmp_path):
    case = valid_test_case()
    case["id"] = ""
    path = write_dataset(tmp_path, {"test_cases": [case]})

    with pytest.raises(ValueError, match="non-empty string ID"):
        load_evaluation_dataset(path)


def test_rejects_non_string_test_case_id(tmp_path):
    case = valid_test_case()
    case["id"] = 123
    path = write_dataset(tmp_path, {"test_cases": [case]})

    with pytest.raises(ValueError, match="non-empty string ID"):
        load_evaluation_dataset(path)


def test_rejects_duplicate_test_case_ids(tmp_path):
    first = valid_test_case()
    second = valid_test_case()
    second["name"] = "Another test"

    path = write_dataset(
        tmp_path,
        {"test_cases": [first, second]},
    )

    with pytest.raises(ValueError, match="Duplicate test case ID"):
        load_evaluation_dataset(path)


@pytest.mark.parametrize(
    "difficulty",
    ["expert", "", "unknown"],
)
def test_rejects_invalid_difficulty(tmp_path, difficulty):
    case = valid_test_case()
    case["difficulty"] = difficulty
    path = write_dataset(tmp_path, {"test_cases": [case]})

    with pytest.raises(ValueError, match="Invalid difficulty"):
        load_evaluation_dataset(path)


def test_rejects_missing_expected_outcomes(tmp_path):
    case = valid_test_case()
    del case["expected"]
    path = write_dataset(tmp_path, {"test_cases": [case]})

    with pytest.raises(ValueError, match="exactly one expected outcome"):
        load_evaluation_dataset(path)


def test_rejects_both_expected_outcomes(tmp_path):
    case = valid_test_case()
    case["expected_exception"] = "ValueError"
    path = write_dataset(tmp_path, {"test_cases": [case]})

    with pytest.raises(ValueError, match="exactly one expected outcome"):
        load_evaluation_dataset(path)


def test_rejects_unsupported_expected_exception(tmp_path):
    case = valid_test_case()
    del case["expected"]
    case["expected_exception"] = "TypeError"
    path = write_dataset(tmp_path, {"test_cases": [case]})

    with pytest.raises(ValueError, match="Unsupported expected exception"):
        load_evaluation_dataset(path)


def test_accepts_supported_expected_exception(tmp_path):
    case = valid_test_case()
    del case["expected"]
    case["expected_exception"] = "ValueError"
    path = write_dataset(tmp_path, {"test_cases": [case]})

    dataset = load_evaluation_dataset(path)

    assert len(dataset["test_cases"]) == 1
