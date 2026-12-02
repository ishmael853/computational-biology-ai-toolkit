import pytest

from src.bio_toolkit.reference import calculate_gc_content_reference
from src.bio_toolkit.ai_candidate import calculate_gc_content
from src.bio_toolkit.ai_candidate_iupac import calculate_gc_content_iupac
from src.bio_toolkit.evaluation import evaluate_candidate, TEST_CASES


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

    assert report["summary"]["total_tests"] == 9
    assert report["summary"]["passed"] == 9
    assert report["summary"]["failed"] == 0
    assert report["summary"]["score_percentage"] == 100.0


def test_evaluator_detects_flawed_candidate():
    report = evaluate_candidate(calculate_gc_content)

    assert report["summary"]["failed"] > 0
    assert report["summary"]["score_percentage"] < 100.0


def test_iupac_candidate_passes_all_cases():
    report = evaluate_candidate(calculate_gc_content_iupac)

    assert report["summary"]["total_tests"] == 9
    assert report["summary"]["passed"] == 9
    assert report["summary"]["failed"] == 0
    assert report["summary"]["score_percentage"] == 100.0


def test_evaluator_returns_individual_test_results():
    report = evaluate_candidate(calculate_gc_content)

    assert len(report["test_results"]) == len(TEST_CASES)

    for result in report["test_results"]:
        assert "test_name" in result
        assert "category" in result
        assert "passed" in result
        assert "expected" in result
        assert "actual" in result
        assert "error" in result


def test_evaluator_returns_category_scores():
    report = evaluate_candidate(calculate_gc_content_iupac)

    assert report["category_scores"]["typical_input"]["score_percentage"] == 100.0
    assert report["category_scores"]["ambiguity_support"]["score_percentage"] == 100.0
    assert report["category_scores"]["input_validation"]["score_percentage"] == 100.0


def test_evaluator_rejects_non_callable_candidate():
    with pytest.raises(TypeError):
        evaluate_candidate("not a function")
