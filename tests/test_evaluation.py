import pytest

from src.bio_toolkit.reference import calculate_gc_content_reference
from src.bio_toolkit.ai_candidate import calculate_gc_content
from src.bio_toolkit.ai_candidate_iupac import calculate_gc_content_iupac
from src.bio_toolkit.evaluation import evaluate_candidate, TEST_CASES
from src.bio_toolkit.benchmark_dataset import load_evaluation_dataset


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
