import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

COMPARISON_REPORT_SCHEMA_VERSION = "1.0"


def _validate_comparison_result(result: Any) -> dict[str, Any]:
    """Validate the persisted experiment comparison result."""

    if not isinstance(result, dict):
        raise ValueError("Comparison result must be a dictionary.")

    required_fields = (
        "comparison_version",
        "dataset",
        "prompt_version",
        "model_count",
        "model_comparison",
        "comparison_notice",
        "persistence",
    )

    missing = [field for field in required_fields if field not in result]

    if missing:
        raise ValueError(
            "Comparison result is missing required fields: " + ", ".join(missing)
        )

    dataset = result["dataset"]
    persistence = result["persistence"]
    models = result["model_comparison"]

    if not isinstance(dataset, dict):
        raise ValueError("Comparison dataset must be a dictionary.")

    for field in ("name", "version", "total_cases"):
        if field not in dataset:
            raise ValueError(f"Comparison dataset is missing '{field}'.")

    if not isinstance(persistence, dict):
        raise ValueError("Persistence metadata must be a dictionary.")

    for field in (
        "experiment_id",
        "experiment_name",
        "total_runs",
        "completed_runs",
        "excluded_runs",
        "excluded_by_status",
        "distinct_model_configurations",
    ):
        if field not in persistence:
            raise ValueError(f"Persistence metadata is missing '{field}'.")

    if not isinstance(models, list) or len(models) < 2:
        raise ValueError("Comparison must contain at least two model results.")

    if result["model_count"] != len(models):
        raise ValueError("Model count does not match comparison results.")

    if not isinstance(result["comparison_notice"], str):
        raise ValueError("Comparison notice must be a string.")

    for index, model in enumerate(models):
        if not isinstance(model, dict):
            raise ValueError(f"Model comparison entry {index} must be a dictionary.")

        for field in (
            "provider",
            "model_name",
            "accuracy_percentage",
            "total_cases",
            "persistence_run_id",
            "configuration_snapshot",
        ):
            if field not in model:
                raise ValueError(
                    f"Model comparison entry {index} is missing '{field}'."
                )

        if not isinstance(model["configuration_snapshot"], dict):
            raise ValueError(
                f"Model comparison entry {index} has an invalid configuration."
            )

    if not isinstance(persistence["excluded_by_status"], dict):
        raise ValueError("Excluded run statuses must be a dictionary.")

    return result


def create_experiment_comparison_report(
    comparison_result: dict[str, Any],
) -> dict[str, Any]:
    """Create a versioned report from a persisted experiment comparison."""

    comparison = _validate_comparison_result(comparison_result)
    persistence = comparison["persistence"]

    report = {
        "schema_version": COMPARISON_REPORT_SCHEMA_VERSION,
        "report_type": "persisted_experiment_comparison",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "experiment": {
            "id": persistence["experiment_id"],
            "name": persistence["experiment_name"],
        },
        "comparison": {
            "version": comparison["comparison_version"],
            "dataset": comparison["dataset"],
            "prompt_version": comparison["prompt_version"],
            "model_count": comparison["model_count"],
            "model_comparison": comparison["model_comparison"],
            "notice": comparison["comparison_notice"],
        },
        "persistence": persistence,
    }

    try:
        json.dumps(report, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Comparison report must contain strict JSON values.") from exc

    return report


def save_experiment_comparison_report(
    report: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Save a persisted experiment comparison report as formatted JSON."""

    if not isinstance(report, dict):
        raise ValueError("Report must be a dictionary.")

    try:
        json.dumps(report, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Report must contain strict JSON values.") from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)

    return output_path
