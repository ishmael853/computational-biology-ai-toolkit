import math
from typing import Any

REPORT_CASE_FIELDS = (
    "test_id",
    "test_name",
    "description",
    "category",
    "difficulty",
    "expected",
)

REQUIRED_EXECUTION_FIELDS = {
    "provider",
    "model_name",
    "prompt_version",
    "duration_seconds",
    "cases_submitted",
    "dataset_cases",
    "successful_generations",
    "provider_errors",
}


def _validate_nonnegative_integer(value: Any, field: str) -> None:
    """Validate a nonnegative integer value."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer.")


def _validate_ai_model_report(report: Any) -> dict[str, Any]:
    """Validate an individual AI benchmark report."""

    if not isinstance(report, dict):
        raise ValueError("Each AI benchmark report must be a dictionary.")

    metadata = report.get("evaluation_metadata")
    summary = report.get("summary")
    results = report.get("test_results")
    execution = report.get("execution")

    if not isinstance(metadata, dict):
        raise ValueError("Report evaluation_metadata must be a dictionary.")

    if not isinstance(summary, dict):
        raise ValueError("Report summary must be a dictionary.")

    if not isinstance(results, list) or not results:
        raise ValueError("Report must contain test results.")

    if not isinstance(execution, dict):
        raise ValueError("Report execution metadata must be a dictionary.")

    for field in ("provider", "model_name", "prompt_version"):
        value = metadata.get(field)

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Report metadata field '{field}' is invalid.")

    for field in ("dataset_name", "dataset_version"):
        value = metadata.get(field)

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Report metadata field '{field}' is invalid.")

    missing_execution = REQUIRED_EXECUTION_FIELDS - set(execution)

    if missing_execution:
        raise ValueError(
            "Execution metadata is missing: " + ", ".join(sorted(missing_execution))
        )

    for field in ("provider", "model_name", "prompt_version"):
        value = execution[field]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Execution field '{field}' is invalid.")

        if value != metadata[field]:
            raise ValueError(
                f"Execution and evaluation metadata disagree on '{field}'."
            )

    duration = execution["duration_seconds"]

    if (
        isinstance(duration, bool)
        or not isinstance(duration, (int, float))
        or not math.isfinite(duration)
        or duration < 0
    ):
        raise ValueError("Execution duration must be a finite nonnegative number.")

    for field in (
        "cases_submitted",
        "dataset_cases",
        "successful_generations",
    ):
        _validate_nonnegative_integer(execution[field], field)

    if execution["dataset_cases"] != len(results):
        raise ValueError("Execution dataset_cases does not match test results.")

    if execution["cases_submitted"] != metadata.get("submitted_responses"):
        raise ValueError("Submitted response counts are inconsistent.")

    if execution["dataset_cases"] != metadata.get("total_test_cases"):
        raise ValueError("Dataset case counts are inconsistent.")

    if execution["successful_generations"] > execution["cases_submitted"]:
        raise ValueError("Successful generations exceed submitted cases.")

    provider_errors = execution["provider_errors"]

    if not isinstance(provider_errors, list):
        raise ValueError("Execution provider_errors must be a list.")

    provider_error_ids = set()

    for error in provider_errors:
        if not isinstance(error, dict):
            raise ValueError("Each provider error must be a dictionary.")

        case_id = error.get("case_id")

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Provider error case_id must be a non-empty string.")

        if case_id in provider_error_ids:
            raise ValueError(f"Duplicate provider error for case '{case_id}'.")

        provider_error_ids.add(case_id)

    if (
        len(provider_error_ids) + execution["successful_generations"]
        != (execution["cases_submitted"])
    ):
        raise ValueError("Generation and provider error counts are inconsistent.")

    total_tests = summary.get("total_tests")

    if isinstance(total_tests, bool) or not isinstance(total_tests, int):
        raise ValueError("Summary total_tests must be an integer.")

    _validate_nonnegative_integer(total_tests, "summary.total_tests")

    for field in ("passed", "failed", "missing_responses"):
        _validate_nonnegative_integer(summary.get(field), f"summary.{field}")

    score = summary.get("score_percentage")

    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
        or not 0 <= score <= 100
    ):
        raise ValueError("Summary score_percentage must be between 0 and 100.")

    if summary["total_tests"] != len(results):
        raise ValueError("Summary total_tests does not match test results.")

    if summary["passed"] + summary["failed"] != summary["total_tests"]:
        raise ValueError("Summary passed and failed counts are inconsistent.")

    if (
        execution["cases_submitted"] + summary["missing_responses"]
        != (execution["dataset_cases"])
    ):
        raise ValueError("Submitted and missing response counts are inconsistent.")

    expected_score = round(
        summary["passed"] / summary["total_tests"] * 100,
        2,
    )

    if score != expected_score:
        raise ValueError("Summary score_percentage does not match passed cases.")

    actual_passed = 0
    actual_missing = 0
    result_ids = set()
    result_provider_errors = set()

    for result in results:
        if not isinstance(result, dict):
            raise ValueError("Each test result must be a dictionary.")

        for field in REPORT_CASE_FIELDS:
            if field not in result:
                raise ValueError(f"Test result is missing '{field}'.")

        case_id = result["test_id"]

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Test result test_id must be a non-empty string.")

        if case_id in result_ids:
            raise ValueError(f"Duplicate test result for case '{case_id}'.")

        result_ids.add(case_id)

        if not isinstance(result["passed"], bool):
            raise ValueError(f"Test result '{case_id}' passed must be boolean.")

        if result["passed"]:
            actual_passed += 1

        if result["actual"] is None:
            actual_missing += 1

        if result["actual"] == "ProviderError":
            result_provider_errors.add(case_id)

    if actual_passed != summary["passed"]:
        raise ValueError("Summary passed count does not match test results.")

    if actual_missing != summary["missing_responses"]:
        raise ValueError("Summary missing_responses does not match test results.")

    if result_provider_errors != provider_error_ids:
        raise ValueError("Provider error metadata does not match test results.")

    if len(provider_error_ids) > summary["failed"]:
        raise ValueError("Provider errors exceed the total failed cases.")

    usage_totals = execution.get("usage_totals", {})

    if not isinstance(usage_totals, dict):
        raise ValueError("Execution usage_totals must be a dictionary.")

    for metric, value in usage_totals.items():
        if not isinstance(metric, str) or not metric.strip():
            raise ValueError("Usage metric names must be non-empty strings.")

        _validate_nonnegative_integer(value, f"usage_totals.{metric}")

    return report


def _build_case_signature(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Build a dataset compatibility signature from evaluated cases."""

    return [
        {field: result[field] for field in REPORT_CASE_FIELDS}
        for result in report["test_results"]
    ]


def _build_model_comparison(report: dict[str, Any]) -> dict[str, Any]:
    """Build comparable performance metrics for one model report."""

    metadata = report["evaluation_metadata"]
    summary = report["summary"]
    execution = report["execution"]

    provider_error_ids = {error["case_id"] for error in execution["provider_errors"]}

    invalid_responses = sum(
        result["actual"] == "InvalidModelResponse" for result in report["test_results"]
    )

    provider_failures = len(provider_error_ids)

    missing_responses = summary["missing_responses"]

    incorrect_answers = (
        summary["failed"] - provider_failures - invalid_responses - missing_responses
    )

    return {
        "provider": metadata["provider"],
        "model_name": metadata["model_name"],
        "model_version": metadata.get("model_version"),
        "prompt_version": metadata["prompt_version"],
        "accuracy_percentage": summary["score_percentage"],
        "total_cases": summary["total_tests"],
        "passed": summary["passed"],
        "failed": summary["failed"],
        "incorrect_answers": incorrect_answers,
        "provider_failures": provider_failures,
        "invalid_responses": invalid_responses,
        "missing_responses": missing_responses,
        "successful_generations": execution["successful_generations"],
        "duration_seconds": execution["duration_seconds"],
        "usage_totals": execution.get("usage_totals", {}),
    }


def compare_ai_model_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare AI model benchmark reports using compatible evaluations."""

    if not isinstance(reports, list) or len(reports) < 2:
        raise ValueError("At least two AI benchmark reports are required.")

    validated_reports = [_validate_ai_model_report(report) for report in reports]

    baseline = validated_reports[0]
    baseline_metadata = baseline["evaluation_metadata"]
    baseline_execution = baseline["execution"]
    baseline_signature = _build_case_signature(baseline)

    for index, report in enumerate(validated_reports[1:], start=2):
        metadata = report["evaluation_metadata"]
        execution = report["execution"]

        if metadata["dataset_name"] != baseline_metadata["dataset_name"]:
            raise ValueError(f"Report {index} uses a different dataset name.")

        if metadata["dataset_version"] != baseline_metadata["dataset_version"]:
            raise ValueError(f"Report {index} uses a different dataset version.")

        if execution["prompt_version"] != baseline_execution["prompt_version"]:
            raise ValueError(f"Report {index} uses a different prompt version.")

        if _build_case_signature(report) != baseline_signature:
            raise ValueError(f"Report {index} has incompatible benchmark test cases.")

    comparisons = [_build_model_comparison(report) for report in validated_reports]

    comparisons.sort(
        key=lambda item: item["accuracy_percentage"],
        reverse=True,
    )

    return {
        "comparison_version": "1.0",
        "dataset": {
            "name": baseline_metadata["dataset_name"],
            "version": baseline_metadata["dataset_version"],
            "total_cases": baseline["summary"]["total_tests"],
        },
        "prompt_version": baseline_execution["prompt_version"],
        "model_count": len(comparisons),
        "model_comparison": comparisons,
        "comparison_notice": (
            "Accuracy measures scientific answer correctness. "
            "Provider failures, invalid responses and missing responses "
            "are reported separately. Execution duration and usage "
            "metrics are operational measurements, not accuracy measures."
        ),
    }
