"""Tests for execution reporting and error classification."""

import json

import pytest

from src.bio_toolkit.execution_reporting import (
    ErrorSeverity,
    ExecutionError,
    ExecutionErrorCategory,
    classify_execution_error,
    classify_resource_failure,
    create_execution_report,
    create_report_from_validation,
    execution_report_to_json,
    save_execution_report,
)
from src.bio_toolkit.sandbox_config import DEFAULT_RESOURCE_LIMITS
from src.bio_toolkit.scientific_validator import (
    ScientificTestResult,
    ScientificValidationReport,
)


@pytest.mark.parametrize(
    ("exception_type", "expected_category"),
    [
        ("SyntaxError", ExecutionErrorCategory.SYNTAX_ERROR),
        ("IndentationError", ExecutionErrorCategory.SYNTAX_ERROR),
        ("TypeError", ExecutionErrorCategory.RUNTIME_ERROR),
        ("ValueError", ExecutionErrorCategory.RUNTIME_ERROR),
        ("NameError", ExecutionErrorCategory.RUNTIME_ERROR),
    ],
)
def test_classify_execution_error_by_exception(
    exception_type,
    expected_category,
):
    result = classify_execution_error(
        exception_type=exception_type,
        message="Test error",
    )

    assert result.category == expected_category
    assert result.message == "Test error"


def test_classify_execution_timeout():
    result = classify_execution_error(timed_out=True)

    assert result.category == ExecutionErrorCategory.TIMEOUT
    assert result.severity == ErrorSeverity.HIGH


def test_classify_output_limit():
    result = classify_execution_error(output_truncated=True)

    assert result.category == ExecutionErrorCategory.OUTPUT_LIMIT
    assert result.severity == ErrorSeverity.MEDIUM


def test_classify_sandbox_failure():
    result = classify_execution_error(
        returncode=1,
        message="Docker execution failed",
    )

    assert result.category == ExecutionErrorCategory.SANDBOX_ERROR
    assert result.severity == ErrorSeverity.HIGH


def test_classify_successful_execution():
    result = classify_execution_error()

    assert result.category == ExecutionErrorCategory.NONE
    assert result.severity == ErrorSeverity.NONE


def test_classify_memory_limit():
    result = classify_resource_failure(
        stderr="Container was OOMKilled due to out of memory",
        returncode=137,
    )

    assert result is not None
    assert result.category == ExecutionErrorCategory.MEMORY_LIMIT


def test_classify_process_limit():
    result = classify_resource_failure(
        stderr="fork: Resource temporarily unavailable",
        returncode=1,
    )

    assert result is not None
    assert result.category == ExecutionErrorCategory.PROCESS_LIMIT


def test_unconfirmed_resource_failure_returns_none():
    result = classify_resource_failure(
        stderr="Container exited unexpectedly",
        returncode=137,
    )

    assert result is None


@pytest.fixture
def sample_error():
    return ExecutionError(
        category=ExecutionErrorCategory.RUNTIME_ERROR,
        severity=ErrorSeverity.MEDIUM,
        message="TypeError occurred",
        exception_type="TypeError",
        test_id="DNA001",
    )


def test_create_execution_report(sample_error):
    report = create_execution_report(
        candidate_name="Test Candidate",
        total_tests=10,
        passed_tests=8,
        failed_tests=2,
        score_percentage=80.0,
        duration_seconds=1.25,
        error_summary=(sample_error,),
        resource_limits={"memory_megabytes": 128},
    )

    assert report.candidate_name == "Test Candidate"
    assert report.total_tests == 10
    assert report.passed_tests == 8
    assert report.failed_tests == 2
    assert report.score_percentage == 80.0
    assert report.success is False
    assert report.schema_version == "1.0"
    assert report.generated_at_utc


def test_create_successful_execution_report():
    report = create_execution_report(
        candidate_name="Successful Candidate",
        total_tests=10,
        passed_tests=10,
        failed_tests=0,
        score_percentage=100,
        duration_seconds=2.5,
    )

    assert report.success is True
    assert report.error_summary == ()


@pytest.mark.parametrize(
    "candidate_name",
    ["", "   ", None, 123],
)
def test_create_report_rejects_invalid_candidate_name(candidate_name):
    with pytest.raises(ValueError):
        create_execution_report(
            candidate_name=candidate_name,
            total_tests=1,
            passed_tests=1,
            failed_tests=0,
            score_percentage=100,
            duration_seconds=1,
        )


@pytest.mark.parametrize(
    ("total", "passed", "failed"),
    [
        (-1, 0, 0),
        (1, 2, 0),
        (1, 0, 0),
        (True, 1, 0),
        (1.5, 1, 0),
    ],
)
def test_create_report_rejects_invalid_test_counts(total, passed, failed):
    with pytest.raises(ValueError):
        create_execution_report(
            candidate_name="Test",
            total_tests=total,
            passed_tests=passed,
            failed_tests=failed,
            score_percentage=50,
            duration_seconds=1,
        )


@pytest.mark.parametrize(
    "score",
    [-1, 101, float("inf"), float("nan"), True],
)
def test_create_report_rejects_invalid_scores(score):
    with pytest.raises(ValueError):
        create_execution_report(
            candidate_name="Test",
            total_tests=1,
            passed_tests=1,
            failed_tests=0,
            score_percentage=score,
            duration_seconds=1,
        )


@pytest.mark.parametrize(
    "duration",
    [-1, float("inf"), float("nan"), True],
)
def test_create_report_rejects_invalid_duration(duration):
    with pytest.raises(ValueError):
        create_execution_report(
            candidate_name="Test",
            total_tests=1,
            passed_tests=1,
            failed_tests=0,
            score_percentage=100,
            duration_seconds=duration,
        )


def test_execution_report_to_json():
    report = create_execution_report(
        candidate_name="JSON Candidate",
        total_tests=5,
        passed_tests=4,
        failed_tests=1,
        score_percentage=80,
        duration_seconds=1.5,
    )

    serialized = execution_report_to_json(report)
    parsed = json.loads(serialized)

    assert parsed["candidate_name"] == "JSON Candidate"
    assert parsed["total_tests"] == 5
    assert parsed["passed_tests"] == 4
    assert parsed["failed_tests"] == 1
    assert parsed["success"] is False


def test_execution_report_to_json_rejects_invalid_input():
    with pytest.raises(TypeError):
        execution_report_to_json({"candidate_name": "Invalid"})


def test_save_execution_report(tmp_path):
    report = create_execution_report(
        candidate_name="Persistence Candidate",
        total_tests=3,
        passed_tests=3,
        failed_tests=0,
        score_percentage=100,
        duration_seconds=0.5,
    )

    output_path = tmp_path / "reports" / "execution.json"

    saved_path = save_execution_report(report, output_path)

    assert saved_path == output_path
    assert output_path.exists()

    saved_data = json.loads(output_path.read_text(encoding="utf-8"))

    assert saved_data["candidate_name"] == "Persistence Candidate"
    assert saved_data["success"] is True


def test_execution_report_preserves_individual_test_results():
    test_results = (
        {
            "test_id": "DNA001",
            "passed": True,
            "actual": 50.0,
        },
        {
            "test_id": "DNA002",
            "passed": False,
            "actual": 45.0,
        },
    )

    report = create_execution_report(
        candidate_name="Test Candidate",
        total_tests=2,
        passed_tests=1,
        failed_tests=1,
        score_percentage=50.0,
        duration_seconds=1.5,
        test_results=test_results,
    )

    assert report.test_results == test_results
    assert report.to_dict()["test_results"] == test_results


@pytest.mark.parametrize(
    "test_results",
    [
        [],
        ["invalid result"],
        ({"test_id": "DNA001"}, "invalid result"),
    ],
)
def test_execution_report_rejects_invalid_test_results(test_results):
    with pytest.raises(TypeError, match="test_results"):
        create_execution_report(
            candidate_name="Test Candidate",
            total_tests=0,
            passed_tests=0,
            failed_tests=0,
            score_percentage=0.0,
            duration_seconds=0.0,
            test_results=test_results,
        )


def test_create_report_from_validation():
    validation = ScientificValidationReport(
        candidate_name="Integration Candidate",
        total_tests=2,
        passed=1,
        failed=1,
        score_percentage=50.0,
        execution_timed_out=False,
        output_truncated=False,
        execution_duration_seconds=2.5,
        test_results=(
            ScientificTestResult(
                test_id="DNA001",
                test_name="GC content",
                category="sequence_analysis",
                difficulty="easy",
                passed=True,
                expected=50.0,
                actual=50.0,
            ),
            ScientificTestResult(
                test_id="DNA002",
                test_name="Invalid sequence",
                category="sequence_analysis",
                difficulty="medium",
                passed=False,
                expected="ValueError",
                actual="TypeError",
                error="Unexpected exception.",
            ),
        ),
    )

    report = create_report_from_validation(
        validation,
        DEFAULT_RESOURCE_LIMITS,
    )

    assert report.candidate_name == "Integration Candidate"
    assert report.total_tests == 2
    assert report.passed_tests == 1
    assert report.failed_tests == 1
    assert report.score_percentage == 50.0
    assert report.duration_seconds == 2.5
    assert len(report.test_results) == 2
    assert report.resource_limits["memory_megabytes"] == 128
    assert report.success is False
    assert len(report.error_summary) == 1
    assert (
        report.error_summary[0].category
        == ExecutionErrorCategory.SCIENTIFIC_VALIDATION_ERROR
    )
    assert report.error_summary[0].severity == ErrorSeverity.MEDIUM
    assert report.error_summary[0].test_id == "DNA002"
    assert (
        report.error_summary[0].exception_type
        == "ScientificValidationError"
    )


def test_create_report_from_validation_rejects_invalid_report():
    with pytest.raises(TypeError, match="validation_report"):
        create_report_from_validation(
            {"candidate_name": "Invalid"},
            DEFAULT_RESOURCE_LIMITS,
        )


def test_create_report_from_validation_rejects_invalid_resource_limits():
    validation = ScientificValidationReport(
        candidate_name="Test Candidate",
        total_tests=0,
        passed=0,
        failed=0,
        score_percentage=0.0,
        execution_timed_out=False,
        output_truncated=False,
        execution_duration_seconds=0.0,
        test_results=(),
    )

    with pytest.raises(TypeError, match="resource_limits"):
        create_report_from_validation(validation, {})

