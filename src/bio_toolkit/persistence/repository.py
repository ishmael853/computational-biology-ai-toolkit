from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from bio_toolkit.persistence.models import Experiment, ExperimentRun, WorkerInstance

_UNSET = object()


class ExperimentRepository:
    """Persistence operations for experiments and their independent runs."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def register_worker(
        self,
        instance_id: str,
        worker_id: str,
        now: datetime | None = None,
    ) -> WorkerInstance:
        """Register a worker process instance."""
        if not isinstance(instance_id, str) or not instance_id.strip():
            raise ValueError("instance_id must be a non-empty string.")
        if len(instance_id) > 64:
            raise ValueError("instance_id must not exceed 64 characters.")
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string.")
        if len(worker_id) > 100:
            raise ValueError("worker_id must not exceed 100 characters.")

        registered_at = now or datetime.now(UTC)
        if (
            not isinstance(registered_at, datetime)
            or registered_at.tzinfo is None
            or registered_at.utcoffset() is None
        ):
            raise ValueError("now must be a timezone-aware datetime.")
        if self.session.get(WorkerInstance, instance_id) is not None:
            raise ValueError("instance_id is already registered.")

        worker = WorkerInstance(
            instance_id=instance_id,
            worker_id=worker_id,
            status="starting",
            started_at=registered_at,
            last_heartbeat_at=registered_at,
        )
        self.session.add(worker)
        self.session.flush()
        return worker

    def update_worker_status(
        self,
        instance_id: str,
        status: str,
        current_run_id: UUID | None = None,
        last_completed_at: datetime | None = None,
        last_error: str | None | object = _UNSET,
        now: datetime | None = None,
    ) -> bool:
        """Update worker lifecycle state without changing run leases."""
        valid_statuses = {"starting", "idle", "busy", "stopping", "stopped"}
        if not isinstance(status, str) or status not in valid_statuses:
            raise ValueError("Unsupported worker status.")

        updated_at = now or datetime.now(UTC)
        if (
            not isinstance(updated_at, datetime)
            or updated_at.tzinfo is None
            or updated_at.utcoffset() is None
        ):
            raise ValueError("now must be a timezone-aware datetime.")
        if last_completed_at is not None and (
            not isinstance(last_completed_at, datetime)
            or last_completed_at.tzinfo is None
            or last_completed_at.utcoffset() is None
        ):
            raise ValueError("last_completed_at must be timezone-aware.")
        if (
            last_error is not _UNSET
            and last_error is not None
            and not isinstance(last_error, str)
        ):
            raise ValueError("last_error must be a string or None.")

        worker = self.session.get(WorkerInstance, instance_id)
        if worker is None:
            return False

        worker.status = status
        worker.current_run_id = current_run_id
        worker.last_heartbeat_at = updated_at
        if last_completed_at is not None:
            worker.last_completed_at = last_completed_at
        if last_error is None or isinstance(last_error, str):
            worker.last_error = last_error
        self.session.flush()
        return True

    def heartbeat_worker(
        self,
        instance_id: str,
        now: datetime | None = None,
    ) -> bool:
        """Refresh only the worker process heartbeat timestamp."""
        heartbeat_at = now or datetime.now(UTC)
        if (
            not isinstance(heartbeat_at, datetime)
            or heartbeat_at.tzinfo is None
            or heartbeat_at.utcoffset() is None
        ):
            raise ValueError("now must be a timezone-aware datetime.")

        worker = self.session.get(WorkerInstance, instance_id)
        if worker is None:
            return False

        worker.last_heartbeat_at = heartbeat_at
        self.session.flush()
        return True

    def list_workers(
        self,
        limit: int = 100,
        offset: int = 0,
    ) -> list[WorkerInstance]:
        """List worker instances ordered by most recent heartbeat."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer.")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer.")

        statement = (
            select(WorkerInstance)
            .order_by(
                WorkerInstance.last_heartbeat_at.desc(),
                WorkerInstance.instance_id.asc(),
            )
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(statement).all())

    def get_run_status_counts(self) -> dict[str, int]:
        """Return run counts grouped by lifecycle status."""
        statuses = ("pending", "running", "completed", "failed", "cancelled")
        statement = select(ExperimentRun.status, func.count(ExperimentRun.id)).group_by(
            ExperimentRun.status
        )
        counts = dict(self.session.execute(statement).all())
        result = {status: int(counts.get(status, 0)) for status in statuses}
        result["total"] = sum(result.values())
        return result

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
        max_attempts: int = 3,
    ) -> ExperimentRun:
        if (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or not 1 <= max_attempts <= 10
        ):
            raise ValueError("max_attempts must be an integer between 1 and 10.")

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
            max_attempts=max_attempts,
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
            .order_by(ExperimentRun.created_at.desc())
            .offset(offset)
        )
        if limit is not None:
            statement = statement.limit(limit)

        return list(self.session.scalars(statement).all())

    def recover_stale_runs(self, cutoff: datetime) -> list[ExperimentRun]:
        """Recover running jobs whose worker leases have expired.

        Cancellation-requested jobs are marked cancelled. Other jobs with
        retry attempts remaining return to the queue; exhausted jobs fail.
        The caller owns the transaction.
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
                ExperimentRun.status == "running",
                ExperimentRun.lease_expires_at.is_not(None),
                ExperimentRun.lease_expires_at <= cutoff,
            )
            .order_by(ExperimentRun.lease_expires_at.asc())
        )
        if self.session.get_bind().dialect.name == "postgresql":
            statement = statement.with_for_update(skip_locked=True)

        expired_runs = list(self.session.scalars(statement).all())
        recovered_at = datetime.now(UTC)
        recovered: list[ExperimentRun] = []

        for run in expired_runs:
            run.execution_metadata = {
                **run.execution_metadata,
                "recovery_reason": "expired_worker_lease",
                "recovered_at_utc": recovered_at.isoformat(),
            }
            run.worker_id = None
            run.lease_expires_at = None

            if run.cancel_requested_at is not None:
                run.status = "cancelled"
                run.completed_at = recovered_at
                run.execution_metadata["cancellation_reason"] = (
                    "requested_before_lease_expiry"
                )
            elif run.attempt_count < run.max_attempts:
                run.started_at = None
                run.status = "pending"
                run.available_at = recovered_at
                run.execution_metadata["retry_reason"] = "worker_lease_expired"
            else:
                run.status = "failed"
                run.completed_at = recovered_at
                run.execution_metadata["recovery_previous_status"] = "running"

            recovered.append(run)

        self.session.flush()
        return recovered

    def claim_next_run(
        self,
        worker_id: str,
        lease_seconds: int = 300,
        now: datetime | None = None,
    ) -> ExperimentRun | None:
        """Atomically claim the next due pending run."""
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string.")
        if len(worker_id) > 100:
            raise ValueError("worker_id must not exceed 100 characters.")
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, int):
            raise ValueError("lease_seconds must be a positive integer.")
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be a positive integer.")

        claimed_at = now if now is not None else datetime.now(UTC)
        if (
            not isinstance(claimed_at, datetime)
            or claimed_at.tzinfo is None
            or claimed_at.utcoffset() is None
        ):
            raise ValueError("now must be a timezone-aware datetime.")

        lease_expiry = claimed_at + timedelta(seconds=lease_seconds)
        eligible = (
            select(ExperimentRun.id)
            .where(
                ExperimentRun.status == "pending",
                ExperimentRun.available_at <= claimed_at,
                ExperimentRun.attempt_count < ExperimentRun.max_attempts,
            )
            .order_by(
                ExperimentRun.available_at.asc(),
                ExperimentRun.created_at.asc(),
            )
            .limit(1)
        )

        dialect = self.session.get_bind().dialect.name

        if dialect == "postgresql":
            candidate_id = self.session.scalar(
                eligible.with_for_update(skip_locked=True)
            )
            if candidate_id is None:
                return None
            target = ExperimentRun.id == candidate_id
        else:
            target = ExperimentRun.id == eligible.scalar_subquery()

        claim_statement = (
            update(ExperimentRun)
            .where(
                target,
                ExperimentRun.status == "pending",
                ExperimentRun.available_at <= claimed_at,
                ExperimentRun.attempt_count < ExperimentRun.max_attempts,
            )
            .values(
                status="running",
                attempt_count=ExperimentRun.attempt_count + 1,
                started_at=claimed_at,
                worker_id=worker_id,
                lease_expires_at=lease_expiry,
            )
            .returning(ExperimentRun.id)
        )

        claimed_id = self.session.scalar(claim_statement)
        if claimed_id is None:
            return None

        self.session.flush()
        run = self.get_run(claimed_id)
        if run is not None:
            self.session.refresh(run)
        return run

    def renew_run_lease(
        self,
        run_id: UUID,
        worker_id: str,
        lease_seconds: int = 300,
        now: datetime | None = None,
    ) -> ExperimentRun:
        """Extend an active worker lease without allowing ownership takeover."""
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string.")
        if (
            isinstance(lease_seconds, bool)
            or not isinstance(lease_seconds, int)
            or lease_seconds <= 0
        ):
            raise ValueError("lease_seconds must be a positive integer.")

        renewed_at = now if now is not None else datetime.now(UTC)
        if (
            not isinstance(renewed_at, datetime)
            or renewed_at.tzinfo is None
            or renewed_at.utcoffset() is None
        ):
            raise ValueError("now must be a timezone-aware datetime.")

        statement = (
            update(ExperimentRun)
            .where(
                ExperimentRun.id == run_id,
                ExperimentRun.status == "running",
                ExperimentRun.worker_id == worker_id,
                ExperimentRun.lease_expires_at > renewed_at,
                ExperimentRun.cancel_requested_at.is_(None),
            )
            .values(lease_expires_at=renewed_at + timedelta(seconds=lease_seconds))
            .returning(ExperimentRun.id)
        )
        renewed_id = self.session.scalar(
            statement.execution_options(synchronize_session=False)
        )
        if renewed_id is None:
            raise ValueError("Worker no longer owns this run or its lease has expired.")

        self.session.flush()
        run = self.get_run(renewed_id)
        if run is None:
            raise ValueError("Renewed experiment run could not be retrieved.")
        self.session.refresh(run)
        return run

    def request_run_cancellation(
        self,
        run_id: UUID,
        now: datetime | None = None,
    ) -> ExperimentRun | None:
        """Cancel pending work or request cooperative cancellation of active work."""
        requested_at = now if now is not None else datetime.now(UTC)
        if (
            not isinstance(requested_at, datetime)
            or requested_at.tzinfo is None
            or requested_at.utcoffset() is None
        ):
            raise ValueError("now must be a timezone-aware datetime.")

        pending_statement = (
            update(ExperimentRun)
            .where(
                ExperimentRun.id == run_id,
                ExperimentRun.status == "pending",
            )
            .values(
                status="cancelled",
                cancel_requested_at=requested_at,
                completed_at=requested_at,
                worker_id=None,
                lease_expires_at=None,
            )
            .returning(ExperimentRun.id)
        )
        updated_id = self.session.scalar(
            pending_statement.execution_options(synchronize_session=False)
        )

        if updated_id is None:
            running_statement = (
                update(ExperimentRun)
                .where(
                    ExperimentRun.id == run_id,
                    ExperimentRun.status == "running",
                    ExperimentRun.cancel_requested_at.is_(None),
                )
                .values(cancel_requested_at=requested_at)
                .returning(ExperimentRun.id)
            )
            updated_id = self.session.scalar(
                running_statement.execution_options(synchronize_session=False)
            )

        if updated_id is None:
            return self.get_run(run_id)

        self.session.flush()
        run = self.get_run(updated_id)
        if run is not None:
            self.session.refresh(run)
        return run

    def _finalize_claimed_run(
        self,
        run_id: UUID,
        worker_id: str,
        new_status: str,
        report: dict[str, Any] | None = None,
        execution_metadata: dict[str, Any] | None = None,
        duration_seconds: float | None = None,
        now: datetime | None = None,
        require_cancel_requested: bool = False,
    ) -> ExperimentRun:
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string.")
        if new_status == "completed" and report is None:
            raise ValueError("A completed run must include a report.")
        if duration_seconds is not None and duration_seconds < 0:
            raise ValueError("duration_seconds must not be negative.")

        finalized_at = now if now is not None else datetime.now(UTC)
        if (
            not isinstance(finalized_at, datetime)
            or finalized_at.tzinfo is None
            or finalized_at.utcoffset() is None
        ):
            raise ValueError("now must be a timezone-aware datetime.")

        values: dict[str, Any] = {
            "status": new_status,
            "completed_at": finalized_at,
            "duration_seconds": duration_seconds,
            "worker_id": None,
            "lease_expires_at": None,
        }
        if report is not None:
            values["report"] = report
        if execution_metadata is not None:
            run = self.get_run(run_id)
            if run is None:
                raise ValueError("Experiment run does not exist.")
            values["execution_metadata"] = {
                **run.execution_metadata,
                **execution_metadata,
            }

        conditions = [
            ExperimentRun.id == run_id,
            ExperimentRun.status == "running",
            ExperimentRun.worker_id == worker_id,
            ExperimentRun.lease_expires_at > finalized_at,
        ]
        if require_cancel_requested:
            conditions.append(ExperimentRun.cancel_requested_at.is_not(None))
        else:
            conditions.append(ExperimentRun.cancel_requested_at.is_(None))

        statement = (
            update(ExperimentRun)
            .where(*conditions)
            .values(**values)
            .returning(ExperimentRun.id)
        )
        finalized_id = self.session.scalar(
            statement.execution_options(synchronize_session=False)
        )
        if finalized_id is None:
            raise ValueError("Worker no longer owns this run or its lease has expired.")

        self.session.flush()
        run = self.get_run(finalized_id)
        if run is None:
            raise ValueError("Finalized experiment run could not be retrieved.")
        self.session.refresh(run)
        return run

    def complete_claimed_run(
        self,
        run_id: UUID,
        worker_id: str,
        report: dict[str, Any],
        execution_metadata: dict[str, Any] | None = None,
        duration_seconds: float | None = None,
        now: datetime | None = None,
    ) -> ExperimentRun:
        """Complete a run only while the caller holds its active lease."""
        return self._finalize_claimed_run(
            run_id,
            worker_id,
            "completed",
            report=report,
            execution_metadata=execution_metadata,
            duration_seconds=duration_seconds,
            now=now,
        )

    def retry_claimed_run(
        self,
        run_id: UUID,
        worker_id: str,
        retry_delay_seconds: int,
        execution_metadata: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> ExperimentRun:
        """Requeue a failed attempt while its worker still owns the lease."""
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string.")
        if len(worker_id) > 100:
            raise ValueError("worker_id must not exceed 100 characters.")
        if (
            isinstance(retry_delay_seconds, bool)
            or not isinstance(retry_delay_seconds, int)
            or retry_delay_seconds < 0
        ):
            raise ValueError("retry_delay_seconds must be a non-negative integer.")

        retried_at = now if now is not None else datetime.now(UTC)
        if (
            not isinstance(retried_at, datetime)
            or retried_at.tzinfo is None
            or retried_at.utcoffset() is None
        ):
            raise ValueError("now must be a timezone-aware datetime.")

        run = self.get_run(run_id)
        if run is None:
            raise ValueError("Experiment run does not exist.")
        if run.attempt_count >= run.max_attempts:
            raise ValueError("Experiment run has exhausted its retry attempts.")

        metadata = {
            **run.execution_metadata,
            **(execution_metadata or {}),
            "retry_reason": "execution_failure",
            "retry_scheduled_at_utc": retried_at.isoformat(),
        }

        statement = (
            update(ExperimentRun)
            .where(
                ExperimentRun.id == run_id,
                ExperimentRun.status == "running",
                ExperimentRun.worker_id == worker_id,
                ExperimentRun.lease_expires_at > retried_at,
                ExperimentRun.attempt_count < ExperimentRun.max_attempts,
                ExperimentRun.cancel_requested_at.is_(None),
            )
            .values(
                status="pending",
                available_at=retried_at + timedelta(seconds=retry_delay_seconds),
                started_at=None,
                completed_at=None,
                duration_seconds=None,
                report=None,
                worker_id=None,
                lease_expires_at=None,
                execution_metadata=metadata,
            )
            .returning(ExperimentRun.id)
        )
        retried_id = self.session.scalar(
            statement.execution_options(synchronize_session=False)
        )
        if retried_id is None:
            raise ValueError(
                "Worker no longer owns this run, its lease expired, "
                "or cancellation was requested."
            )

        self.session.flush()
        retried = self.get_run(retried_id)
        if retried is None:
            raise ValueError("Retried experiment run could not be retrieved.")
        self.session.refresh(retried)
        return retried

    def fail_claimed_run(
        self,
        run_id: UUID,
        worker_id: str,
        execution_metadata: dict[str, Any] | None = None,
        duration_seconds: float | None = None,
        now: datetime | None = None,
    ) -> ExperimentRun:
        """Fail a run only while the caller holds its active lease."""
        return self._finalize_claimed_run(
            run_id,
            worker_id,
            "failed",
            execution_metadata=execution_metadata,
            duration_seconds=duration_seconds,
            now=now,
        )

    def cancel_claimed_run(
        self,
        run_id: UUID,
        worker_id: str,
        execution_metadata: dict[str, Any] | None = None,
        duration_seconds: float | None = None,
        now: datetime | None = None,
    ) -> ExperimentRun:
        """Finalize cancellation while the worker still holds its active lease."""
        return self._finalize_claimed_run(
            run_id,
            worker_id,
            "cancelled",
            execution_metadata=execution_metadata,
            duration_seconds=duration_seconds,
            now=now,
            require_cancel_requested=True,
        )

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
