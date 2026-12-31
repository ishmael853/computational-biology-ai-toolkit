from datetime import datetime
from statistics import mean, median, pstdev
from typing import Any

from bio_toolkit.ai_model_comparison import (
    _build_case_signature,
    _validate_ai_model_report,
)
from bio_toolkit.provider_identity import normalize_provider_identity

REPEATABILITY_VERSION = "1.0"


def _validate_run_timestamp(report: dict[str, Any]) -> str:
    """Validate and return a unique run's evaluation timestamp."""

    metadata = report["evaluation_metadata"]
    timestamp = metadata.get("evaluated_at_utc")

    if not isinstance(timestamp, str) or not timestamp.strip():
        raise ValueError("Report evaluated_at_utc must be a non-empty string.")

    try:
        parsed = datetime.fromisoformat(timestamp)
    except ValueError as exc:
        raise ValueError(
            "Report evaluated_at_utc must be a valid ISO timestamp."
        ) from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("Report evaluated_at_utc must include a timezone.")

    return timestamp


def _validate_repeatability_compatibility(
    reports: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Validate reports and ensure they represent repeat runs of one model."""

    if not isinstance(reports, list) or len(reports) < 2:
        raise ValueError("At least two benchmark runs are required.")

    validated = [_validate_ai_model_report(report) for report in reports]

    baseline = validated[0]
    baseline_metadata = baseline["evaluation_metadata"]
    baseline_execution = baseline["execution"]
    baseline_signature = _build_case_signature(baseline)

    baseline_identity = (
        normalize_provider_identity(baseline_metadata["provider"]),
        baseline_metadata["model_name"],
        baseline_metadata.get("model_version"),
        baseline_metadata["prompt_version"],
    )

    timestamps = set()

    for index, report in enumerate(validated, start=1):
        metadata = report["evaluation_metadata"]
        execution = report["execution"]

        identity = (
            normalize_provider_identity(metadata["provider"]),
            metadata["model_name"],
            metadata.get("model_version"),
            metadata["prompt_version"],
        )

        if identity != baseline_identity:
            raise ValueError(
                f"Run {index} has a different provider, model, "
                "model version, or prompt version."
            )

        if metadata["dataset_name"] != baseline_metadata["dataset_name"]:
            raise ValueError(f"Run {index} uses a different dataset name.")

        if metadata["dataset_version"] != baseline_metadata["dataset_version"]:
            raise ValueError(f"Run {index} uses a different dataset version.")

        if execution["prompt_version"] != baseline_execution["prompt_version"]:
            raise ValueError(f"Run {index} uses a different prompt version.")

        if _build_case_signature(report) != baseline_signature:
            raise ValueError(f"Run {index} has incompatible benchmark test cases.")

        timestamp = _validate_run_timestamp(report)

        if timestamp in timestamps:
            raise ValueError("Duplicate benchmark run timestamp detected.")

        timestamps.add(timestamp)

    return validated


def _statistics(values: list[float]) -> dict[str, float]:
    """Calculate descriptive statistics for a non-empty numeric series."""

    if not values:
        raise ValueError("Statistical analysis requires at least one value.")

    minimum = min(values)
    maximum = max(values)

    return {
        "mean": round(mean(values), 6),
        "median": round(median(values), 6),
        "minimum": round(minimum, 6),
        "maximum": round(maximum, 6),
        "range": round(maximum - minimum, 6),
        "standard_deviation": round(pstdev(values), 6),
    }


def _case_output(result: dict[str, Any]) -> tuple[str, Any]:
    """Represent a case outcome for cross-run output consistency checks."""

    return (
        "missing" if result["actual"] is None else "reported",
        result["actual"],
    )


def _build_case_repeatability(
    reports: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Measure pass rates and output consistency for individual cases."""

    baseline_results = reports[0]["test_results"]
    run_count = len(reports)
    case_analysis = []

    for baseline_result in baseline_results:
        case_id = baseline_result["test_id"]

        matching_results = [
            next(
                result
                for result in report["test_results"]
                if result["test_id"] == case_id
            )
            for report in reports
        ]

        passed_count = sum(result["passed"] for result in matching_results)
        pass_rate = passed_count / run_count * 100

        outputs = [_case_output(result) for result in matching_results]
        output_consistent = all(output == outputs[0] for output in outputs[1:])

        case_analysis.append(
            {
                "test_id": case_id,
                "test_name": baseline_result["test_name"],
                "runs": run_count,
                "passed": passed_count,
                "failed": run_count - passed_count,
                "pass_rate_percentage": round(pass_rate, 2),
                "output_consistent": output_consistent,
                "observed_outputs": [
                    {
                        "actual": result["actual"],
                        "passed": result["passed"],
                    }
                    for result in matching_results
                ],
                "unstable": pass_rate not in (0, 100) or not output_consistent,
            }
        )

    return case_analysis


def _build_run_metrics(report: dict[str, Any]) -> dict[str, Any]:
    """Extract scientific and operational metrics from one run."""

    metadata = report["evaluation_metadata"]
    summary = report["summary"]
    execution = report["execution"]

    provider_failures = len(execution["provider_errors"])

    invalid_responses = sum(
        result["actual"] == "InvalidModelResponse" for result in report["test_results"]
    )

    missing_responses = summary["missing_responses"]

    incorrect_answers = (
        summary["failed"] - provider_failures - invalid_responses - missing_responses
    )

    return {
        "run_id": metadata["evaluated_at_utc"],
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


def _build_operational_analysis(
    run_metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize execution reliability and operational variability."""

    usage_values: dict[str, list[int]] = {}

    for run in run_metrics:
        for metric, value in run["usage_totals"].items():
            usage_values.setdefault(metric, []).append(value)

    return {
        "provider_failures": sum(run["provider_failures"] for run in run_metrics),
        "invalid_responses": sum(run["invalid_responses"] for run in run_metrics),
        "missing_responses": sum(run["missing_responses"] for run in run_metrics),
        "incorrect_answers": sum(run["incorrect_answers"] for run in run_metrics),
        "successful_generations": sum(
            run["successful_generations"] for run in run_metrics
        ),
        "duration_seconds": _statistics(
            [run["duration_seconds"] for run in run_metrics]
        ),
        "usage_metrics": {
            metric: {
                "runs_available": len(values),
                **_statistics([float(value) for value in values]),
            }
            for metric, values in sorted(usage_values.items())
        },
    }


def analyze_ai_benchmark_repeatability(
    reports: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Analyze repeatability across multiple compatible runs of one AI model.

    Reports are validated but never modified. Scientific accuracy,
    case-level output consistency, execution reliability, and operational
    variability are reported independently.
    """

    validated_reports = _validate_repeatability_compatibility(reports)

    run_metrics = [_build_run_metrics(report) for report in validated_reports]

    accuracies = [run["accuracy_percentage"] for run in run_metrics]

    case_analysis = _build_case_repeatability(validated_reports)

    unstable_cases = [case["test_id"] for case in case_analysis if case["unstable"]]

    baseline = validated_reports[0]
    metadata = baseline["evaluation_metadata"]

    return {
        "repeatability_version": REPEATABILITY_VERSION,
        "model": {
            "provider": metadata["provider"],
            "model_name": metadata["model_name"],
            "model_version": metadata.get("model_version"),
            "prompt_version": metadata["prompt_version"],
        },
        "dataset": {
            "name": metadata["dataset_name"],
            "version": metadata["dataset_version"],
            "total_cases": baseline["summary"]["total_tests"],
        },
        "run_count": len(run_metrics),
        "accuracy": {
            **_statistics(accuracies),
            "unstable": len(set(accuracies)) > 1,
        },
        "case_repeatability": {
            "case_count": len(case_analysis),
            "stable_cases": len(case_analysis) - len(unstable_cases),
            "unstable_case_count": len(unstable_cases),
            "unstable_case_ids": unstable_cases,
            "cases": case_analysis,
        },
        "operational_reliability": _build_operational_analysis(run_metrics),
        "run_results": run_metrics,
        "repeatability_notice": (
            "Accuracy statistics measure variation in scientific correctness. "
            "Case-level output consistency measures whether reported outcomes "
            "remain identical across runs. Provider failures, invalid responses, "
            "and missing responses are reported separately. Duration and usage "
            "statistics measure operational variability, not scientific accuracy."
        ),
    }
