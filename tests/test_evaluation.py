import pytest

from src.bio_toolkit.reference import calculate_gc_content_reference
from src.bio_toolkit.ai_candidate import calculate_gc_content
from src.bio_toolkit.evaluation import evaluate_candidate


def test_reference_implementation():
    assert calculate_gc_content_reference("ATGC") == 50.0


def test_reference_rejects_invalid_sequence():
    with pytest.raises(ValueError):
        calculate_gc_content_reference("ATGX")


def test_reference_rejects_empty_sequence():
    with pytest.raises(ValueError):
        calculate_gc_content_reference("")


def test_evaluator_passes_correct_implementation():
    report = evaluate_candidate(calculate_gc_content_reference)

    assert report["summary"]["total_tests"] == 6
    assert report["summary"]["passed"] == 6
    assert report["summary"]["failed"] == 0
    assert report["summary"]["score_percentage"] == 100.0


def test_evaluator_detects_flawed_candidate():
    report = evaluate_candidate(calculate_gc_content)

    assert report["summary"]["failed"] > 0
    assert report["summary"]["score_percentage"] < 100.0


def test_evaluator_returns_individual_test_results():
    report = evaluate_candidate(calculate_gc_content)

    assert len(report["test_results"]) == 6

    for result in report["test_results"]:
        assert "test_name" in result
        assert "passed" in result
        assert "expected" in result
        assert "actual" in result
