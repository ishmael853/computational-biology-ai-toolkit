import json
from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from bio_toolkit.ai_benchmark_repeatability import (
    analyze_ai_benchmark_repeatability,
)
from bio_toolkit.ai_model_comparison import _validate_ai_model_report
from bio_toolkit.persistence.models import ExperimentRun
from bio_toolkit.persistence.repository import ExperimentRepository
from bio_toolkit.provider_identity import normalize_provider_identity


def _validate_persisted_run(run: ExperimentRun) -> dict[str, Any]:
    """Validate a completed run and return its benchmark report."""

    report = run.report

    if not isinstance(report, dict):
        raise ValueError(f"Completed run {run.id} does not contain a valid report.")

    report = _validate_ai_model_report(report)
    metadata = report["evaluation_metadata"]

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


def _group_key(run: ExperimentRun, report: dict[str, Any]) -> str:
    """Build a deterministic key using validated report identity metadata."""

    metadata = report["evaluation_metadata"]

    return json.dumps(
        {
            "provider": normalize_provider_identity(metadata["provider"]),
            "model_name": metadata["model_name"],
            "model_version": metadata.get("model_version"),
            "configuration": run.configuration_snapshot,
            "dataset_name": metadata["dataset_name"],
            "dataset_version": metadata["dataset_version"],
            "prompt_version": metadata["prompt_version"],
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _configuration_drift(runs: list[ExperimentRun]) -> dict[str, Any]:
    """Summarize configuration variation across completed runs."""

    configurations = {
        json.dumps(
            run.configuration_snapshot,
            sort_keys=True,
            separators=(",", ":"),
        )
        for run in runs
    }

    all_keys = {key for run in runs for key in run.configuration_snapshot}

    changed_keys = []

    for key in sorted(all_keys):
        values = {
            json.dumps(
                run.configuration_snapshot.get(key),
                sort_keys=True,
                separators=(",", ":"),
            )
            for run in runs
        }
        if len(values) > 1:
            changed_keys.append(key)

    return {
        "distinct_configuration_count": len(configurations),
        "changed_top_level_keys": changed_keys,
    }


def analyze_experiment_reproducibility(
    session: Session,
    experiment_id: UUID,
) -> dict[str, Any]:
    """
    Analyze repeatability within compatible persisted configuration groups.

    Completed runs are grouped by model identity, configuration, dataset,
    and prompt version. Groups with fewer than two runs are retained but
    do not receive statistical variance estimates.
    """

    repository = ExperimentRepository(session)
    experiment = repository.get_experiment(experiment_id)

    if experiment is None:
        raise ValueError("Experiment does not exist.")

    runs = repository.list_runs(experiment_id=experiment_id, limit=None)

    excluded_by_status: dict[str, int] = {}
    completed_runs: list[ExperimentRun] = []
    grouped_runs: dict[str, list[tuple[ExperimentRun, dict[str, Any]]]] = {}

    for run in runs:
        if run.status != "completed":
            excluded_by_status[run.status] = excluded_by_status.get(run.status, 0) + 1
            continue

        report = _validate_persisted_run(run)
        completed_runs.append(run)
        grouped_runs.setdefault(_group_key(run, report), []).append((run, report))

    groups = []

    for group_key, entries in sorted(grouped_runs.items()):
        group_runs = [entry[0] for entry in entries]
        reports = [entry[1] for entry in entries]
        first_run = group_runs[0]

        group = {
            "group_id": group_key,
            "identity": {
                "provider": reports[0]["evaluation_metadata"]["provider"],
                "model_name": reports[0]["evaluation_metadata"]["model_name"],
                "model_version": reports[0]["evaluation_metadata"].get("model_version"),
                "dataset_name": reports[0]["evaluation_metadata"]["dataset_name"],
                "dataset_version": reports[0]["evaluation_metadata"]["dataset_version"],
                "prompt_version": reports[0]["evaluation_metadata"]["prompt_version"],
                "configuration_snapshot": dict(first_run.configuration_snapshot),
            },
            "run_count": len(group_runs),
            "persistence_run_ids": [str(run.id) for run in group_runs],
        }

        if len(group_runs) < 2:
            group["status"] = "insufficient_runs"
            group["analysis"] = None
        else:
            analysis = analyze_ai_benchmark_repeatability(reports)

            for run_result, run in zip(
                analysis["run_results"],
                group_runs,
                strict=True,
            ):
                run_result["persistence_run_id"] = str(run.id)

            group["status"] = "analyzed"
            group["analysis"] = analysis

        groups.append(group)

    return {
        "reproducibility_version": "1.0",
        "persistence": {
            "experiment_id": str(experiment.id),
            "experiment_name": experiment.name,
            "total_runs": len(runs),
            "completed_runs": len(completed_runs),
            "excluded_runs": len(runs) - len(completed_runs),
            "excluded_by_status": dict(sorted(excluded_by_status.items())),
        },
        "configuration_drift": _configuration_drift(completed_runs),
        "group_count": len(groups),
        "analyzed_group_count": sum(group["status"] == "analyzed" for group in groups),
        "insufficient_group_count": sum(
            group["status"] == "insufficient_runs" for group in groups
        ),
        "groups": groups,
    }
