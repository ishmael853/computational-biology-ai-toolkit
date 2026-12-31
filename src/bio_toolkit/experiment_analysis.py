from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from bio_toolkit.ai_benchmark_repeatability import (
    analyze_ai_benchmark_repeatability,
)
from bio_toolkit.persistence.repository import ExperimentRepository
from bio_toolkit.provider_identity import normalize_provider_identity


def _validate_persisted_metadata(run: Any, report: dict[str, Any]) -> None:
    """Ensure persisted run identity agrees with its benchmark report."""

    metadata = report.get("evaluation_metadata")

    if not isinstance(metadata, dict):
        raise ValueError(f"Run {run.id} has invalid evaluation metadata.")

    fields = (
        "provider",
        "model_name",
        "model_version",
        "dataset_name",
        "dataset_version",
        "prompt_version",
    )

    for field in fields:
        stored_value = getattr(run, field)

        report_value = metadata.get(field)
        if field == "provider":
            report_value = normalize_provider_identity(report_value)

        if stored_value is not None and stored_value != report_value:
            raise ValueError(
                f"Persisted run {run.id} disagrees with its report on '{field}'."
            )


def analyze_persisted_experiment(
    session: Session,
    experiment_id: UUID,
) -> dict[str, Any]:
    """
    Analyze completed benchmark runs belonging to one persisted experiment.

    Incomplete runs are excluded and counted by status. Completed runs must
    contain valid reports whose metadata agrees with their persisted records.
    """

    repository = ExperimentRepository(session)
    experiment = repository.get_experiment(experiment_id)

    if experiment is None:
        raise ValueError("Experiment does not exist.")

    runs = repository.list_runs(experiment_id=experiment_id, limit=None)

    excluded_by_status: dict[str, int] = {}
    completed_runs = []
    reports: list[dict[str, Any]] = []

    for run in runs:
        if run.status != "completed":
            excluded_by_status[run.status] = excluded_by_status.get(run.status, 0) + 1
            continue

        report = run.report

        if not isinstance(report, dict):
            raise ValueError(f"Completed run {run.id} does not contain a valid report.")

        _validate_persisted_metadata(run, report)
        completed_runs.append(run)
        reports.append(report)

    if len(completed_runs) < 2:
        raise ValueError("At least two completed runs with valid reports are required.")

    result = analyze_ai_benchmark_repeatability(reports)

    total_submitted = sum(report["execution"]["cases_submitted"] for report in reports)
    total_successful = sum(
        report["execution"]["successful_generations"] for report in reports
    )

    result["operational_reliability"]["generation_success_rate_percentage"] = (
        round(total_successful / total_submitted * 100, 6) if total_submitted else None
    )

    for run_result, run in zip(
        result["run_results"],
        completed_runs,
        strict=True,
    ):
        run_result["persistence_run_id"] = str(run.id)

    result["persistence"] = {
        "experiment_id": str(experiment.id),
        "experiment_name": experiment.name,
        "total_runs": len(runs),
        "completed_runs": len(completed_runs),
        "excluded_runs": len(runs) - len(completed_runs),
        "excluded_by_status": dict(sorted(excluded_by_status.items())),
    }

    return result
