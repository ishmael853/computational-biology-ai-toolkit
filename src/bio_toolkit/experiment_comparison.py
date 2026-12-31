import json
from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from bio_toolkit.ai_model_comparison import compare_ai_model_reports
from bio_toolkit.persistence.models import ExperimentRun
from bio_toolkit.persistence.repository import ExperimentRepository
from bio_toolkit.provider_identity import normalize_provider_identity


def _validate_persisted_run(run: ExperimentRun) -> dict[str, Any]:
    """Validate persisted run metadata and return its benchmark report."""

    report = run.report

    if not isinstance(report, dict):
        raise ValueError(f"Completed run {run.id} does not contain a valid report.")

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

    if not isinstance(run.configuration_snapshot, dict):
        raise ValueError(f"Run {run.id} has an invalid configuration snapshot.")

    return report


def _configuration_key(run: ExperimentRun) -> str:
    """Build a deterministic key for a model and its configuration."""

    return json.dumps(
        {
            "provider": run.provider,
            "model_name": run.model_name,
            "model_version": run.model_version,
            "configuration": run.configuration_snapshot,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def compare_persisted_experiment_runs(
    session: Session,
    experiment_id: UUID,
) -> dict[str, Any]:
    """
    Compare completed persisted runs within one experiment.

    Incomplete runs are excluded and counted by status. Completed reports
    are validated and compared using the existing AI model comparison engine.
    """

    repository = ExperimentRepository(session)
    experiment = repository.get_experiment(experiment_id)

    if experiment is None:
        raise ValueError("Experiment does not exist.")

    runs = repository.list_runs(experiment_id=experiment_id, limit=None)

    excluded_by_status: dict[str, int] = {}
    completed_runs: list[ExperimentRun] = []
    reports: list[dict[str, Any]] = []

    for run in runs:
        if run.status != "completed":
            excluded_by_status[run.status] = excluded_by_status.get(run.status, 0) + 1
            continue

        reports.append(_validate_persisted_run(run))
        completed_runs.append(run)

    if len(completed_runs) < 2:
        raise ValueError("At least two completed runs with valid reports are required.")

    result = compare_ai_model_reports(reports)

    def report_score(run: ExperimentRun) -> float:
        report = run.report
        if not isinstance(report, dict):
            raise ValueError(f"Completed run {run.id} does not contain a valid report.")
        return report["summary"]["score_percentage"]

    ordered_runs = sorted(
        completed_runs,
        key=report_score,
        reverse=True,
    )

    for comparison, run in zip(
        result["model_comparison"],
        ordered_runs,
        strict=True,
    ):
        comparison["persistence_run_id"] = str(run.id)
        comparison["configuration_snapshot"] = dict(run.configuration_snapshot)

    configuration_keys = {_configuration_key(run) for run in completed_runs}

    result["persistence"] = {
        "experiment_id": str(experiment.id),
        "experiment_name": experiment.name,
        "total_runs": len(runs),
        "completed_runs": len(completed_runs),
        "excluded_runs": len(runs) - len(completed_runs),
        "excluded_by_status": dict(sorted(excluded_by_status.items())),
        "distinct_model_configurations": len(configuration_keys),
    }

    return result
