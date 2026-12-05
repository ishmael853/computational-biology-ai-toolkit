from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any


class ExecutionErrorCategory(StrEnum):
    """Standardized categories for sandbox execution failures."""

    NONE = "none"
    SYNTAX_ERROR = "syntax_error"
    RUNTIME_ERROR = "runtime_error"
    TIMEOUT = "timeout"
    MEMORY_LIMIT = "memory_limit"
    PROCESS_LIMIT = "process_limit"
    OUTPUT_LIMIT = "output_limit"
    SANDBOX_ERROR = "sandbox_error"
    SCIENTIFIC_VALIDATION_ERROR = "scientific_validation_error"
    UNKNOWN_ERROR = "unknown_error"


class ErrorSeverity(StrEnum):
    """Severity assigned to an execution failure."""

    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass(frozen=True)
class ExecutionError:
    """Structured description of an execution failure."""

    category: ExecutionErrorCategory
    severity: ErrorSeverity
    message: str
    exception_type: str | None = None
    test_id: str | None = None


@dataclass(frozen=True)
class ExecutionReport:
    """Complete report for one scientific code execution."""

    schema_version: str
    candidate_name: str
    generated_at_utc: str
    success: bool
    total_tests: int
    passed_tests: int
    failed_tests: int
    score_percentage: float
    duration_seconds: float
    error_summary: tuple[ExecutionError, ...]
    resource_limits: dict[str, Any]
    execution_metadata: dict[str, Any]
    test_results: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Convert the report into a JSON-compatible dictionary."""
        return asdict(self)


def classify_execution_error(
    exception_type: str | None = None,
    message: str = "",
    timed_out: bool = False,
    output_truncated: bool = False,
    returncode: int = 0,
) -> ExecutionError:
    """Classify an execution failure and assign an appropriate severity."""

    if timed_out:
        return ExecutionError(
            category=ExecutionErrorCategory.TIMEOUT,
            severity=ErrorSeverity.HIGH,
            message=message or "Execution exceeded its time limit.",
        )

    if output_truncated:
        return ExecutionError(
            category=ExecutionErrorCategory.OUTPUT_LIMIT,
            severity=ErrorSeverity.MEDIUM,
            message=message or "Execution output exceeded the permitted limit.",
        )

    if exception_type == "ScientificValidationError":
        return ExecutionError(
            category=ExecutionErrorCategory.SCIENTIFIC_VALIDATION_ERROR,
            severity=ErrorSeverity.MEDIUM,
            message=message or "Scientific validation failed.",
            exception_type=exception_type,
        )

    if exception_type in ("SyntaxError", "IndentationError"):
        return ExecutionError(
            category=ExecutionErrorCategory.SYNTAX_ERROR,
            severity=ErrorSeverity.MEDIUM,
            message=message or "Generated code contains a syntax error.",
            exception_type=exception_type,
        )

    if exception_type:
        return ExecutionError(
            category=ExecutionErrorCategory.RUNTIME_ERROR,
            severity=ErrorSeverity.MEDIUM,
            message=message or "Execution raised an exception.",
            exception_type=exception_type,
        )

    if returncode != 0:
        return ExecutionError(
            category=ExecutionErrorCategory.SANDBOX_ERROR,
            severity=ErrorSeverity.HIGH,
            message=message or "Sandbox execution failed.",
        )

    return ExecutionError(
        category=ExecutionErrorCategory.NONE,
        severity=ErrorSeverity.NONE,
        message=message or "Execution completed successfully.",
    )


def classify_resource_failure(
    stderr: str,
    returncode: int,
) -> ExecutionError | None:
    """Identify resource failures using explicit execution evidence."""

    normalized_stderr = stderr.lower()

    if any(
        indicator in normalized_stderr
        for indicator in ("out of memory", "oomkilled", "memory limit")
    ):
        return ExecutionError(
            category=ExecutionErrorCategory.MEMORY_LIMIT,
            severity=ErrorSeverity.CRITICAL,
            message="Execution encountered a memory resource limit.",
        )

    if any(
        indicator in normalized_stderr
        for indicator in (
            "resource temporarily unavailable",
            "pids limit",
            "cannot fork",
        )
    ):
        return ExecutionError(
            category=ExecutionErrorCategory.PROCESS_LIMIT,
            severity=ErrorSeverity.HIGH,
            message="Execution encountered a process resource limit.",
        )

    return None


def create_execution_report(
    candidate_name: str,
    total_tests: int,
    passed_tests: int,
    failed_tests: int,
    score_percentage: float,
    duration_seconds: float,
    error_summary: tuple[ExecutionError, ...] = (),
    resource_limits: dict[str, Any] | None = None,
    execution_metadata: dict[str, Any] | None = None,
    test_results: tuple[dict[str, Any], ...] = (),
) -> ExecutionReport:
    """Create a validated, timestamped execution report."""

    if not isinstance(candidate_name, str) or not candidate_name.strip():
        raise ValueError("candidate_name cannot be empty.")

    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in (total_tests, passed_tests, failed_tests)
    ):
        raise ValueError("Test counts must be non-negative integers.")

    if passed_tests + failed_tests != total_tests:
        raise ValueError("Passed and failed counts must equal total tests.")

    if (
        isinstance(score_percentage, bool)
        or not isinstance(score_percentage, (int, float))
        or not math.isfinite(score_percentage)
        or not 0 <= score_percentage <= 100
    ):
        raise ValueError("score_percentage must be between 0 and 100.")

    if (
        isinstance(duration_seconds, bool)
        or not isinstance(duration_seconds, (int, float))
        or not math.isfinite(duration_seconds)
        or duration_seconds < 0
    ):
        raise ValueError("duration_seconds must be finite and non-negative.")

    if not all(isinstance(error, ExecutionError) for error in error_summary):
        raise TypeError("error_summary must contain ExecutionError objects.")

    if not isinstance(test_results, tuple) or not all(
        isinstance(result, dict) for result in test_results
    ):
        raise TypeError("test_results must be a tuple of dictionaries.")

    return ExecutionReport(
        schema_version="1.0",
        candidate_name=candidate_name,
        generated_at_utc=datetime.now(UTC).isoformat(),
        success=failed_tests == 0 and not error_summary,
        total_tests=total_tests,
        passed_tests=passed_tests,
        failed_tests=failed_tests,
        score_percentage=round(score_percentage, 2),
        duration_seconds=round(duration_seconds, 6),
        error_summary=error_summary,
        resource_limits=resource_limits or {},
        execution_metadata=execution_metadata or {},
        test_results=test_results,
    )


def execution_report_to_json(report: ExecutionReport) -> str:
    """Serialize an execution report into strict, formatted JSON."""

    if not isinstance(report, ExecutionReport):
        raise TypeError("report must be an ExecutionReport.")

    return json.dumps(
        report.to_dict(),
        indent=4,
        ensure_ascii=False,
        allow_nan=False,
    )


def save_execution_report(
    report: ExecutionReport,
    output_path: str | Path,
) -> Path:
    """Save an execution report as a JSON file."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    serialized_report = execution_report_to_json(report)

    output_path.write_text(
        serialized_report + "\n",
        encoding="utf-8",
    )

    return output_path


def create_report_from_validation(
    validation_report: Any,
    resource_limits: Any,
) -> ExecutionReport:
    """Convert a scientific validation report into an execution report."""

    required_attributes = (
        "candidate_name",
        "total_tests",
        "passed",
        "failed",
        "score_percentage",
        "execution_duration_seconds",
        "test_results",
        "execution_timed_out",
        "output_truncated",
    )

    if not all(hasattr(validation_report, name) for name in required_attributes):
        raise TypeError("validation_report has an invalid structure.")

    if not hasattr(resource_limits, "__dataclass_fields__"):
        raise TypeError("resource_limits must be a dataclass instance.")

    test_results = tuple(
        asdict(result) if hasattr(result, "__dataclass_fields__") else result
        for result in validation_report.test_results
    )

    errors = tuple(
        ExecutionError(
            category=ExecutionErrorCategory.SCIENTIFIC_VALIDATION_ERROR,
            severity=ErrorSeverity.MEDIUM,
            message=result.error or "Scientific test validation failed.",
            exception_type="ScientificValidationError",
            test_id=result.test_id,
        )
        for result in validation_report.test_results
        if not result.passed
    )

    return create_execution_report(
        candidate_name=validation_report.candidate_name,
        total_tests=validation_report.total_tests,
        passed_tests=validation_report.passed,
        failed_tests=validation_report.failed,
        score_percentage=validation_report.score_percentage,
        duration_seconds=validation_report.execution_duration_seconds,
        error_summary=errors,
        resource_limits=asdict(resource_limits),
        execution_metadata={
            "execution_timed_out": validation_report.execution_timed_out,
            "output_truncated": validation_report.output_truncated,
        },
        test_results=test_results,
    )
