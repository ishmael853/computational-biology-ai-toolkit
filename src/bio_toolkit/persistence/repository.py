from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from bio_toolkit.persistence.models import Experiment, ExperimentRun


class ExperimentRepository:
    """Persistence operations for experiments and their independent runs."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def create_experiment(
        self,
        name: str,
        description: str | None = None,
        configuration: dict[str, Any] | None = None,
        owner_id: UUID | None = None,
    ) -> Experiment:
        experiment = Experiment(
            name=name,
            description=description,
            configuration=configuration if configuration is not None else {},
            owner_id=owner_id,
        )
        self.session.add(experiment)
        self.session.flush()
        return experiment

    def get_experiment(self, experiment_id: UUID) -> Experiment | None:
        return self.session.get(Experiment, experiment_id)

    def get_accessible_experiment(
        self,
        experiment_id: UUID,
        user_id: UUID,
        is_admin: bool = False,
    ) -> Experiment | None:
        statement = select(Experiment).where(Experiment.id == experiment_id)

        if not is_admin:
            statement = statement.where(Experiment.owner_id == user_id)

        return self.session.scalar(statement)

    def list_experiments_for_owner(
        self,
        owner_id: UUID,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Experiment]:
        statement = (
            select(Experiment)
            .where(Experiment.owner_id == owner_id)
            .order_by(Experiment.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(statement).all())

    def list_all_experiments(
        self,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Experiment]:
        return self.list_experiments(limit=limit, offset=offset)

    def list_experiments(
        self,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Experiment]:
        statement = (
            select(Experiment)
            .order_by(Experiment.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(statement).all())

    def create_run(
        self,
        experiment_id: UUID,
        provider: str,
        model_name: str,
        configuration_snapshot: dict[str, Any] | None = None,
        model_version: str | None = None,
        dataset_name: str | None = None,
        dataset_version: str | None = None,
        prompt_version: str | None = None,
        report_schema_version: str | None = None,
    ) -> ExperimentRun:
        if self.get_experiment(experiment_id) is None:
            raise ValueError("Experiment does not exist.")

        run = ExperimentRun(
            experiment_id=experiment_id,
            provider=provider,
            model_name=model_name,
            configuration_snapshot=configuration_snapshot
            if configuration_snapshot is not None
            else {},
            model_version=model_version,
            dataset_name=dataset_name,
            dataset_version=dataset_version,
            prompt_version=prompt_version,
            report_schema_version=report_schema_version,
        )
        self.session.add(run)
        self.session.flush()
        return run

    def get_run(self, run_id: UUID) -> ExperimentRun | None:
        return self.session.get(ExperimentRun, run_id)

    def list_runs(
        self,
        experiment_id: UUID,
        limit: int | None = 50,
        offset: int = 0,
    ) -> list[ExperimentRun]:
        statement = (
            select(ExperimentRun)
            .where(ExperimentRun.experiment_id == experiment_id)
            .order_by(ExperimentRun.started_at.desc())
            .offset(offset)
        )
        if limit is not None:
            statement = statement.limit(limit)

        return list(self.session.scalars(statement).all())

    def recover_stale_runs(self, cutoff: datetime) -> list[ExperimentRun]:
        """Mark pending or running runs older than a UTC cutoff as failed.

        The caller owns the transaction and must commit or roll it back.
        Recovery is explicit and does not retry interrupted executions.
        """
        if (
            not isinstance(cutoff, datetime)
            or cutoff.tzinfo is None
            or cutoff.utcoffset() is None
        ):
            raise ValueError("cutoff must be a timezone-aware datetime.")

        statement = (
            select(ExperimentRun)
            .where(
                ExperimentRun.status.in_({"pending", "running"}),
                ExperimentRun.started_at < cutoff,
            )
            .order_by(ExperimentRun.started_at.asc())
        )
        if self.session.get_bind().dialect.name == "postgresql":
            statement = statement.with_for_update(skip_locked=True)

        stale_runs = list(self.session.scalars(statement).all())

        if not stale_runs:
            return []

        recovered_at = datetime.now(UTC).isoformat()

        for run in stale_runs:
            previous_status = run.status
            run.status = "failed"
            run.completed_at = datetime.now(UTC)
            run.execution_metadata = {
                **run.execution_metadata,
                "recovery_reason": "stale_run_recovery",
                "recovery_previous_status": previous_status,
                "recovered_at_utc": recovered_at,
            }

        self.session.flush()
        return stale_runs

    def transition_run(
        self,
        run_id: UUID,
        new_status: str,
        report: dict[str, Any] | None = None,
        execution_metadata: dict[str, Any] | None = None,
        duration_seconds: float | None = None,
    ) -> ExperimentRun:
        run = self.get_run(run_id)
        if run is None:
            raise ValueError("Experiment run does not exist.")

        allowed_transitions = {
            "pending": {"running", "failed", "cancelled"},
            "running": {"completed", "failed", "cancelled"},
            "completed": set(),
            "failed": set(),
            "cancelled": set(),
        }

        if new_status not in allowed_transitions.get(run.status, set()):
            raise ValueError(
                f"Invalid run status transition: {run.status} -> {new_status}."
            )

        if new_status == "completed" and report is None:
            raise ValueError("A completed run must include a report.")

        run.status = new_status

        if execution_metadata is not None:
            run.execution_metadata = {
                **run.execution_metadata,
                **execution_metadata,
            }

        if new_status == "completed":
            run.report = report
            run.completed_at = datetime.now(UTC)
            run.duration_seconds = duration_seconds

        elif new_status in {"failed", "cancelled"}:
            run.completed_at = datetime.now(UTC)
            run.duration_seconds = duration_seconds

        self.session.flush()
        return run
