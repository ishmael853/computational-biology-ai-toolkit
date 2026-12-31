from datetime import UTC, datetime, timedelta

import pytest

from bio_toolkit.persistence.config import load_database_settings
from bio_toolkit.persistence.database import (
    create_database_engine,
    create_session_factory,
)
from bio_toolkit.persistence.models import Base
from bio_toolkit.persistence.repository import ExperimentRepository


@pytest.fixture
def session_factory():
    engine = create_database_engine(load_database_settings({"APP_ENV": "testing"}))
    Base.metadata.create_all(engine)
    yield create_session_factory(engine)
    engine.dispose()


def test_creates_and_retrieves_experiment(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment(
            "DNA benchmark",
            description="Repeated model evaluation",
            configuration={"seed": 42},
        )
        session.commit()
        stored = repository.get_experiment(experiment.id)
        assert stored is not None
        assert stored.name == "DNA benchmark"
        assert stored.configuration == {"seed": 42}


def test_creates_and_lists_independent_runs(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Repeated evaluation")
        first = repository.create_run(
            experiment.id,
            "ollama",
            "model-a",
            configuration_snapshot={"temperature": 0.2},
        )
        second = repository.create_run(experiment.id, "ollama", "model-a")
        session.commit()

        runs = repository.list_runs(experiment.id)
        assert len(runs) == 2
        assert first.id != second.id
        assert first.configuration_snapshot == {"temperature": 0.2}


def test_lists_experiments_with_pagination(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        repository.create_experiment("First")
        repository.create_experiment("Second")
        repository.create_experiment("Third")
        session.commit()

        assert len(repository.list_experiments(limit=2)) == 2
        assert len(repository.list_experiments(limit=2, offset=2)) == 1


def test_rejects_run_for_missing_experiment(session_factory):
    from uuid import uuid4

    with session_factory() as session:
        repository = ExperimentRepository(session)
        with pytest.raises(ValueError, match="Experiment does not exist"):
            repository.create_run(uuid4(), "ollama", "model-a")


def test_completes_run_and_persists_report(session_factory):
    report = {"summary": {"passed": 8, "failed": 2}}
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Completion test")
        run = repository.create_run(experiment.id, "ollama", "model-a")

        repository.transition_run(run.id, "running")
        repository.transition_run(
            run.id,
            "completed",
            report=report,
            execution_metadata={"successful_generations": 10},
            duration_seconds=12.5,
        )
        session.commit()

        stored = repository.get_run(run.id)
        assert stored is not None
        assert stored.status == "completed"
        assert stored.report == report
        assert stored.execution_metadata == {"successful_generations": 10}
        assert stored.duration_seconds == 12.5
        assert stored.completed_at is not None


def test_completed_run_requires_report(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Missing report")
        run = repository.create_run(experiment.id, "ollama", "model-a")
        repository.transition_run(run.id, "running")

        with pytest.raises(ValueError, match="must include a report"):
            repository.transition_run(run.id, "completed")


def test_rejects_invalid_and_terminal_status_transitions(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Status test")
        run = repository.create_run(experiment.id, "ollama", "model-a")

        with pytest.raises(ValueError, match="Invalid run status transition"):
            repository.transition_run(run.id, "completed", report={"ok": True})

        repository.transition_run(run.id, "running")
        repository.transition_run(run.id, "completed", report={"ok": True})

        with pytest.raises(ValueError, match="Invalid run status transition"):
            repository.transition_run(run.id, "failed")


def test_failed_run_is_terminal(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Failure test")
        run = repository.create_run(experiment.id, "ollama", "model-a")

        repository.transition_run(
            run.id,
            "failed",
            execution_metadata={"error": "Provider unavailable"},
        )
        session.commit()

        stored = repository.get_run(run.id)
        assert stored is not None
        assert stored.status == "failed"
        assert stored.completed_at is not None

        with pytest.raises(ValueError, match="Invalid run status transition"):
            repository.transition_run(run.id, "running")


def test_retrieves_missing_run_as_none(session_factory):
    from uuid import uuid4

    with session_factory() as session:
        repository = ExperimentRepository(session)
        assert repository.get_run(uuid4()) is None


def test_completed_report_is_immutable_through_direct_orm_access(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Immutable report test")
        run = repository.create_run(experiment.id, "ollama", "model-a")
        repository.transition_run(run.id, "running")
        repository.transition_run(run.id, "completed", report={"score": 95})
        session.commit()

        run.report = {"score": 100}
        with pytest.raises(ValueError, match="reports are immutable"):
            session.flush()

        session.rollback()


def test_lists_all_runs_when_limit_is_none(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Unbounded history")

        for _ in range(5):
            repository.create_run(experiment.id, "ollama", "model-a")

        session.commit()

        assert len(repository.list_runs(experiment.id, limit=2)) == 2
        assert len(repository.list_runs(experiment.id, limit=None)) == 5


def test_transaction_rollback_removes_experiment_and_run(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Rollback recovery test")
        run = repository.create_run(experiment.id, "ollama", "model-a")

        experiment_id = experiment.id
        run_id = run.id

        session.rollback()

    with session_factory() as verification_session:
        repository = ExperimentRepository(verification_session)

        assert repository.get_experiment(experiment_id) is None
        assert repository.get_run(run_id) is None


def test_recovers_only_runs_with_expired_worker_leases(session_factory):
    from datetime import UTC, datetime, timedelta

    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Worker lease recovery")

        stale_run = repository.create_run(experiment.id, "ollama", "model-a")
        active_run = repository.create_run(experiment.id, "ollama", "model-b")
        pending_run = repository.create_run(experiment.id, "ollama", "model-c")
        session.commit()

        claimed_at = datetime.now(UTC) + timedelta(seconds=1)
        claimed_stale = repository.claim_next_run(
            "worker-stale", lease_seconds=60, now=claimed_at
        )
        assert claimed_stale is not None
        claimed_active = repository.claim_next_run(
            "worker-active", lease_seconds=60, now=claimed_at
        )
        assert claimed_active is not None
        session.commit()

        cutoff = claimed_at + timedelta(seconds=120)
        stale_run.lease_expires_at = cutoff - timedelta(seconds=1)
        active_run.lease_expires_at = cutoff + timedelta(seconds=60)
        session.commit()

        recovered = repository.recover_stale_runs(cutoff=cutoff)

        assert [run.id for run in recovered] == [stale_run.id]
        assert recovered[0].status == "pending"
        assert recovered[0].worker_id is None
        assert recovered[0].lease_expires_at is None
        assert recovered[0].execution_metadata["recovery_reason"] == (
            "expired_worker_lease"
        )

        session.commit()

        assert repository.get_run(active_run.id).status == "running"
        assert repository.get_run(pending_run.id).status == "pending"


def test_stale_run_recovery_does_not_change_terminal_runs(session_factory):
    from datetime import UTC, datetime, timedelta

    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Terminal recovery safety")
        run = repository.create_run(experiment.id, "ollama", "model-a")

        repository.transition_run(run.id, "running")
        repository.transition_run(run.id, "completed", report={"score": 95})

        cutoff = datetime.now(UTC) + timedelta(hours=1)
        recovered = repository.recover_stale_runs(cutoff=cutoff)

        assert recovered == []
        assert repository.get_run(run.id).status == "completed"


@pytest.mark.parametrize(
    "cutoff",
    [
        "2026-12-22T00:00:00Z",
        None,
        __import__("datetime").datetime(2026, 12, 22),
    ],
)
def test_stale_run_recovery_rejects_invalid_cutoffs(session_factory, cutoff):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        with pytest.raises(ValueError, match="timezone-aware datetime"):
            repository.recover_stale_runs(cutoff=cutoff)


def test_recovers_interrupted_run_after_session_restart(session_factory):
    from datetime import UTC, datetime, timedelta

    claimed_at = datetime.now(UTC) + timedelta(seconds=1)
    cutoff = claimed_at + timedelta(seconds=120)

    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Session restart recovery")
        repository.create_run(experiment.id, "ollama", "model-restart")
        session.commit()

        claimed = repository.claim_next_run(
            "worker-before-restart", lease_seconds=60, now=claimed_at
        )
        assert claimed is not None
        run_id = claimed.id
        session.commit()

    with session_factory() as recovery_session:
        repository = ExperimentRepository(recovery_session)
        recovered = repository.recover_stale_runs(cutoff=cutoff)

        assert len(recovered) == 1
        assert recovered[0].id == run_id
        assert recovered[0].status == "pending"
        assert recovered[0].worker_id is None
        assert recovered[0].lease_expires_at is None
        recovery_session.commit()


def test_experiment_access_is_scoped_to_owner(session_factory):
    from bio_toolkit.api.users import create_user

    with session_factory() as session:
        first_user = create_user(
            session, "owner1@example.com", "StrongPassword123!", role="researcher"
        )
        second_user = create_user(
            session, "owner2@example.com", "StrongPassword123!", role="researcher"
        )
        repository = ExperimentRepository(session)

        first_experiment = repository.create_experiment(
            "First user's experiment", owner_id=first_user.id
        )
        second_experiment = repository.create_experiment(
            "Second user's experiment", owner_id=second_user.id
        )
        legacy_experiment = repository.create_experiment("Legacy CLI experiment")
        session.commit()

        assert (
            repository.get_accessible_experiment(first_experiment.id, first_user.id)
            is not None
        )
        assert (
            repository.get_accessible_experiment(second_experiment.id, first_user.id)
            is None
        )
        assert (
            repository.get_accessible_experiment(legacy_experiment.id, first_user.id)
            is None
        )

        owned = repository.list_experiments_for_owner(first_user.id)
        assert [experiment.id for experiment in owned] == [first_experiment.id]


def test_administrator_can_access_owned_and_legacy_experiments(session_factory):
    from bio_toolkit.api.users import create_user

    with session_factory() as session:
        researcher = create_user(
            session, "researcher@example.com", "StrongPassword123!", role="researcher"
        )
        administrator = create_user(
            session, "admin@example.com", "StrongPassword123!", role="admin"
        )
        repository = ExperimentRepository(session)

        owned_experiment = repository.create_experiment(
            "Research experiment", owner_id=researcher.id
        )
        legacy_experiment = repository.create_experiment("Legacy experiment")
        session.commit()

        assert (
            repository.get_accessible_experiment(
                owned_experiment.id, administrator.id, is_admin=True
            )
            is not None
        )
        assert (
            repository.get_accessible_experiment(
                legacy_experiment.id, administrator.id, is_admin=True
            )
            is not None
        )

        all_experiments = repository.list_all_experiments()
        assert {experiment.id for experiment in all_experiments} == {
            owned_experiment.id,
            legacy_experiment.id,
        }


def test_claims_due_run_and_increments_attempt_count(session_factory):
    now = datetime.now(UTC) + timedelta(seconds=1)
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Claim test")
        run = repository.create_run(experiment.id, "ollama", "model-a")
        claimed = repository.claim_next_run("worker-a", lease_seconds=60, now=now)

        assert claimed is not None
        assert claimed.id == run.id
        assert claimed.status == "running"
        assert claimed.attempt_count == 1
        assert claimed.worker_id == "worker-a"
        assert claimed.lease_expires_at is not None
        session.commit()


def test_claim_next_run_returns_none_when_queue_is_empty(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        assert repository.claim_next_run("worker-empty") is None


def test_lease_renewal_requires_current_worker(session_factory):
    now = datetime.now(UTC) + timedelta(seconds=1)
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Lease renewal")
        run = repository.create_run(experiment.id, "ollama", "model-a")
        claimed = repository.claim_next_run("worker-owner", lease_seconds=30, now=now)
        assert claimed is not None

        renewed = repository.renew_run_lease(
            run.id,
            "worker-owner",
            lease_seconds=90,
            now=now + timedelta(seconds=5),
        )
        assert renewed.lease_expires_at is not None
        assert renewed.lease_expires_at.replace(tzinfo=UTC) == (
            now + timedelta(seconds=95)
        )

        with pytest.raises(ValueError, match="no longer owns"):
            repository.renew_run_lease(
                run.id,
                "worker-other",
                now=now + timedelta(seconds=6),
            )


def test_claimed_run_completion_requires_active_owner(session_factory):
    now = datetime.now(UTC) + timedelta(seconds=1)
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Finalization")
        run = repository.create_run(experiment.id, "ollama", "model-a")
        claimed = repository.claim_next_run("worker-owner", lease_seconds=60, now=now)
        assert claimed is not None

        with pytest.raises(ValueError, match="no longer owns"):
            repository.complete_claimed_run(
                run.id,
                "worker-other",
                {"summary": {"passed": 1}},
                now=now + timedelta(seconds=1),
            )

        completed = repository.complete_claimed_run(
            run.id,
            "worker-owner",
            {"summary": {"passed": 1}},
            execution_metadata={"worker": "worker-owner"},
            duration_seconds=2.5,
            now=now + timedelta(seconds=1),
        )
        assert completed.status == "completed"
        assert completed.report == {"summary": {"passed": 1}}
        assert completed.worker_id is None
        assert completed.lease_expires_at is None
        session.commit()


def test_retry_claimed_run_requeues_without_incrementing_attempt(session_factory):
    now = datetime.now(UTC) + timedelta(seconds=1)
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Retry test")
        run = repository.create_run(experiment.id, "ollama", "model-a", max_attempts=3)
        claimed = repository.claim_next_run("worker-retry", lease_seconds=60, now=now)
        assert claimed is not None

        retry_at = now + timedelta(seconds=2)
        retried = repository.retry_claimed_run(
            run.id,
            "worker-retry",
            retry_delay_seconds=10,
            execution_metadata={"provider_error_count": 1},
            now=retry_at,
        )
        assert retried.status == "pending"
        assert retried.attempt_count == 1
        assert retried.worker_id is None
        assert retried.lease_expires_at is None
        assert retried.started_at is None
        assert retried.execution_metadata["retry_reason"] == "execution_failure"
        assert retried.execution_metadata["provider_error_count"] == 1
        assert retried.available_at.replace(tzinfo=UTC) == (
            retry_at + timedelta(seconds=10)
        )
        session.commit()


def test_pending_run_cancellation_is_immediate(session_factory):
    from datetime import UTC, datetime

    now = datetime.now(UTC)
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Pending cancellation")
        run = repository.create_run(experiment.id, "ollama", "model-a")

        cancelled = repository.request_run_cancellation(run.id, now=now)

        assert cancelled is not None
        assert cancelled.status == "cancelled"
        assert cancelled.cancel_requested_at is not None
        assert cancelled.completed_at is not None
        assert cancelled.worker_id is None
        assert cancelled.lease_expires_at is None
        assert repository.claim_next_run("worker-cancel") is None
        session.commit()


def test_running_cancellation_blocks_renewal_and_retry(session_factory):
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC) + timedelta(seconds=1)
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Running cancellation")
        run = repository.create_run(experiment.id, "ollama", "model-a")
        claimed = repository.claim_next_run("worker-cancel", lease_seconds=60, now=now)
        assert claimed is not None

        requested = repository.request_run_cancellation(
            run.id, now=now + timedelta(seconds=1)
        )
        assert requested is not None
        assert requested.status == "running"
        assert requested.cancel_requested_at is not None

        with pytest.raises(ValueError, match="no longer owns"):
            repository.renew_run_lease(
                run.id, "worker-cancel", now=now + timedelta(seconds=2)
            )

        with pytest.raises(ValueError, match="cancellation was requested"):
            repository.retry_claimed_run(
                run.id,
                "worker-cancel",
                retry_delay_seconds=5,
                now=now + timedelta(seconds=2),
            )

        cancelled = repository.cancel_claimed_run(
            run.id,
            "worker-cancel",
            execution_metadata={"cancellation_reason": "requested"},
            now=now + timedelta(seconds=2),
        )
        assert cancelled.status == "cancelled"
        assert cancelled.execution_metadata["cancellation_reason"] == "requested"
        session.commit()


def test_claimed_run_cannot_be_cancelled_without_request(session_factory):
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC) + timedelta(seconds=1)
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Cancellation guard")
        run = repository.create_run(experiment.id, "ollama", "model-a")
        claimed = repository.claim_next_run("worker-guard", lease_seconds=60, now=now)
        assert claimed is not None

        with pytest.raises(ValueError, match="no longer owns"):
            repository.cancel_claimed_run(
                run.id, "worker-guard", now=now + timedelta(seconds=1)
            )

        stored = repository.get_run(run.id)
        assert stored is not None
        assert stored.status == "running"
        assert stored.cancel_requested_at is None


@pytest.mark.parametrize("max_attempts", [True, 0, 11, 1.5, "3", None])
def test_create_run_rejects_invalid_max_attempts(session_factory, max_attempts):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Invalid attempts")

        with pytest.raises(ValueError, match="max_attempts"):
            repository.create_run(
                experiment.id, "ollama", "model-a", max_attempts=max_attempts
            )


@pytest.mark.parametrize(
    "method,args",
    [
        ("recover_stale_runs", {"cutoff": datetime.now()}),
        ("claim_next_run", {"worker_id": "worker", "now": datetime.now()}),
        (
            "renew_run_lease",
            {"run_id": None, "worker_id": "worker", "now": datetime.now()},
        ),
        ("request_run_cancellation", {"run_id": None, "now": datetime.now()}),
    ],
)
def test_repository_rejects_naive_timestamps(session_factory, method, args):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        with pytest.raises(ValueError, match="timezone-aware"):
            getattr(repository, method)(**args)


@pytest.mark.parametrize(
    ("method", "args", "message"),
    [
        ("claim_next_run", {"worker_id": ""}, "worker_id"),
        ("claim_next_run", {"worker_id": "w" * 101}, "worker_id"),
        (
            "claim_next_run",
            {"worker_id": "worker", "lease_seconds": True},
            "lease_seconds",
        ),
        (
            "claim_next_run",
            {"worker_id": "worker", "lease_seconds": 0},
            "lease_seconds",
        ),
        ("renew_run_lease", {"run_id": None, "worker_id": ""}, "worker_id"),
        (
            "renew_run_lease",
            {"run_id": None, "worker_id": "worker", "lease_seconds": False},
            "lease_seconds",
        ),
        (
            "renew_run_lease",
            {"run_id": None, "worker_id": "worker", "lease_seconds": 0},
            "lease_seconds",
        ),
        (
            "retry_claimed_run",
            {"run_id": None, "worker_id": "", "retry_delay_seconds": 1},
            "worker_id",
        ),
        (
            "retry_claimed_run",
            {"run_id": None, "worker_id": "worker", "retry_delay_seconds": True},
            "retry_delay_seconds",
        ),
        (
            "retry_claimed_run",
            {"run_id": None, "worker_id": "worker", "retry_delay_seconds": -1},
            "retry_delay_seconds",
        ),
    ],
)
def test_repository_rejects_invalid_queue_operation_arguments(
    session_factory, method, args, message
):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        with pytest.raises(ValueError, match=message):
            getattr(repository, method)(**args)


def test_recovers_expired_run_when_retry_attempts_are_exhausted(session_factory):
    now = datetime.now(UTC) + timedelta(seconds=1)

    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Exhausted recovery")
        repository.create_run(experiment.id, "ollama", "model-a", max_attempts=1)
        claimed = repository.claim_next_run("worker-exhausted", 30, now)
        assert claimed is not None

        cutoff = now + timedelta(seconds=60)
        recovered = repository.recover_stale_runs(cutoff)

        assert len(recovered) == 1
        assert recovered[0].status == "failed"
        assert recovered[0].completed_at is not None
        assert recovered[0].worker_id is None
        assert recovered[0].lease_expires_at is None
        assert recovered[0].execution_metadata["recovery_previous_status"] == "running"


def test_cancels_expired_run_with_pending_cancellation_request(session_factory):
    now = datetime.now(UTC) + timedelta(seconds=1)

    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Recovery cancellation")
        run = repository.create_run(experiment.id, "ollama", "model-a")
        claimed = repository.claim_next_run("worker-cancelled", 30, now)
        assert claimed is not None

        repository.request_run_cancellation(run.id, now=now + timedelta(seconds=2))
        recovered = repository.recover_stale_runs(now + timedelta(seconds=60))

        assert len(recovered) == 1
        assert recovered[0].status == "cancelled"
        assert recovered[0].completed_at is not None
        assert recovered[0].worker_id is None
        assert recovered[0].lease_expires_at is None
        assert recovered[0].execution_metadata["cancellation_reason"] == (
            "requested_before_lease_expiry"
        )


@pytest.mark.parametrize(
    ("worker_id", "report", "duration", "now", "message"),
    [
        (" ", {"result": "ok"}, None, None, "worker_id"),
        ("worker-a", None, None, None, "must include a report"),
        ("worker-a", {"result": "ok"}, -1, None, "duration_seconds"),
        (
            "worker-a",
            {"result": "ok"},
            None,
            datetime(2026, 1, 1),
            "timezone-aware",
        ),
    ],
)
def test_complete_claimed_run_rejects_invalid_finalization_arguments(
    session_factory, worker_id, report, duration, now, message
):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Invalid finalization")
        run = repository.create_run(experiment.id, "ollama", "model-a")
        claimed = repository.claim_next_run("worker-a", 300)
        assert claimed is not None

        with pytest.raises(ValueError, match=message):
            repository.complete_claimed_run(
                run.id,
                worker_id,
                report,
                duration_seconds=duration,
                now=now,
            )


def test_retry_claimed_run_rejects_missing_run(session_factory):
    from uuid import uuid4

    with session_factory() as session:
        repository = ExperimentRepository(session)
        with pytest.raises(ValueError, match="does not exist"):
            repository.retry_claimed_run(uuid4(), "worker-a", 1)


def test_retry_claimed_run_rejects_exhausted_attempts(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Exhausted retry")
        repository.create_run(experiment.id, "ollama", "model-a", max_attempts=1)
        claimed = repository.claim_next_run("worker-a", 300)
        assert claimed is not None

        with pytest.raises(ValueError, match="exhausted"):
            repository.retry_claimed_run(claimed.id, "worker-a", 1)


def test_transition_run_rejects_missing_run(session_factory):
    from uuid import uuid4

    with session_factory() as session:
        repository = ExperimentRepository(session)
        with pytest.raises(ValueError, match="does not exist"):
            repository.transition_run(uuid4(), "failed")


def test_retry_claimed_run_rejects_oversized_worker_id(session_factory):
    from uuid import uuid4

    with session_factory() as session:
        repository = ExperimentRepository(session)
        with pytest.raises(ValueError, match="must not exceed 100"):
            repository.retry_claimed_run(uuid4(), "w" * 101, 1)


def test_request_run_cancellation_is_idempotent_for_pending_run(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Repeated cancellation")
        run = repository.create_run(experiment.id, "ollama", "model-a")

        first = repository.request_run_cancellation(run.id)
        second = repository.request_run_cancellation(run.id)

        assert first is not None
        assert second is not None
        assert first.status == second.status == "cancelled"
        assert second.cancel_requested_at == first.cancel_requested_at


def test_request_run_cancellation_is_idempotent_for_running_run(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Repeated running cancellation")
        run = repository.create_run(experiment.id, "ollama", "model-a")
        claimed = repository.claim_next_run("worker-a", 300)
        assert claimed is not None

        first = repository.request_run_cancellation(run.id)
        second = repository.request_run_cancellation(run.id)

        assert first is not None
        assert second is not None
        assert first.status == second.status == "running"
        assert second.cancel_requested_at == first.cancel_requested_at


def test_retry_claimed_run_rejects_naive_timestamp(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Naive retry timestamp")
        run = repository.create_run(experiment.id, "ollama", "model-a")
        claimed = repository.claim_next_run("worker-a", 300)
        assert claimed is not None

        with pytest.raises(ValueError, match="timezone-aware"):
            repository.retry_claimed_run(
                run.id,
                "worker-a",
                1,
                now=datetime(2026, 1, 1),
            )


def test_fail_claimed_run_finalizes_owned_run(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Failure finalization")
        run = repository.create_run(experiment.id, "ollama", "model-a")
        claimed = repository.claim_next_run("worker-fail", 300)
        assert claimed is not None

        failed = repository.fail_claimed_run(
            run.id,
            "worker-fail",
            execution_metadata={"failure_reason": "provider_unavailable"},
            duration_seconds=1.5,
        )

        assert failed.status == "failed"
        assert failed.completed_at is not None
        assert failed.duration_seconds == 1.5
        assert failed.worker_id is None
        assert failed.lease_expires_at is None
        assert failed.execution_metadata["failure_reason"] == "provider_unavailable"


def test_registers_worker_instance(session_factory):
    now = datetime(2026, 12, 31, 7, 0, tzinfo=UTC)

    with session_factory() as session:
        repository = ExperimentRepository(session)
        worker = repository.register_worker("instance-a", "worker-a", now=now)

        assert worker.instance_id == "instance-a"
        assert worker.worker_id == "worker-a"
        assert worker.status == "starting"
        assert worker.started_at == now
        assert worker.last_heartbeat_at == now
        assert worker.current_run_id is None
        assert worker.last_completed_at is None
        assert worker.last_error is None

        session.commit()

        with pytest.raises(ValueError, match="already registered"):
            repository.register_worker("instance-a", "worker-a", now=now)


def test_updates_worker_lifecycle_state(session_factory):
    now = datetime(2026, 12, 31, 7, 0, tzinfo=UTC)
    completed_at = now + timedelta(minutes=5)

    with session_factory() as session:
        repository = ExperimentRepository(session)
        worker = repository.register_worker("instance-b", "worker-b", now=now)

        experiment = repository.create_experiment("Worker lifecycle")
        run = repository.create_run(experiment.id, "gemini", "model-a")

        assert repository.update_worker_status(
            worker.instance_id,
            "busy",
            current_run_id=run.id,
            now=completed_at,
        )
        assert worker.status == "busy"
        assert worker.current_run_id == run.id
        assert worker.last_heartbeat_at == completed_at

        assert repository.update_worker_status(
            worker.instance_id,
            "idle",
            last_completed_at=completed_at,
            now=completed_at + timedelta(minutes=1),
        )
        assert worker.status == "idle"
        assert worker.current_run_id is None
        assert worker.last_completed_at == completed_at


def test_worker_status_preserves_error_unless_explicitly_cleared(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        worker = repository.register_worker("instance-error", "worker-error")

        repository.update_worker_status(
            worker.instance_id,
            "busy",
            last_error="previous failure",
        )
        repository.update_worker_status(worker.instance_id, "idle")
        assert worker.last_error == "previous failure"

        repository.update_worker_status(
            worker.instance_id,
            "idle",
            last_error=None,
        )
        assert worker.last_error is None


def test_worker_heartbeat_changes_only_heartbeat_state(session_factory):
    now = datetime(2026, 12, 31, 7, 0, tzinfo=UTC)
    heartbeat_at = now + timedelta(seconds=30)
    completed_at = now - timedelta(minutes=1)

    with session_factory() as session:
        repository = ExperimentRepository(session)
        worker = repository.register_worker("instance-c", "worker-c", now=now)

        experiment = repository.create_experiment("Worker heartbeat")
        run = repository.create_run(experiment.id, "gemini", "model-a")

        repository.update_worker_status(
            worker.instance_id,
            "busy",
            current_run_id=run.id,
            last_completed_at=completed_at,
            last_error="previous transient error",
            now=now,
        )

        assert repository.heartbeat_worker(worker.instance_id, now=heartbeat_at)
        assert worker.last_heartbeat_at == heartbeat_at
        assert worker.status == "busy"
        assert worker.current_run_id == run.id
        assert worker.last_completed_at == completed_at
        assert worker.last_error == "previous transient error"


def test_lists_workers_by_latest_heartbeat_with_pagination(session_factory):
    now = datetime(2026, 12, 31, 7, 0, tzinfo=UTC)

    with session_factory() as session:
        repository = ExperimentRepository(session)
        repository.register_worker("instance-old", "worker-a", now=now)
        repository.register_worker(
            "instance-new",
            "worker-b",
            now=now + timedelta(minutes=2),
        )
        repository.register_worker(
            "instance-middle",
            "worker-c",
            now=now + timedelta(minutes=1),
        )

        workers = repository.list_workers(limit=2)
        assert [worker.instance_id for worker in workers] == [
            "instance-new",
            "instance-middle",
        ]

        remaining = repository.list_workers(limit=2, offset=2)
        assert [worker.instance_id for worker in remaining] == ["instance-old"]


def test_worker_repository_returns_false_for_missing_instance(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)

        assert not repository.heartbeat_worker("missing-instance")
        assert not repository.update_worker_status("missing-instance", "idle")
        assert repository.list_workers() == []


@pytest.mark.parametrize(
    ("instance_id", "worker_id"),
    [
        ("", "worker-a"),
        ("x" * 65, "worker-a"),
        ("instance-a", ""),
        ("instance-a", "x" * 101),
    ],
)
def test_register_worker_rejects_invalid_identifiers(
    session_factory,
    instance_id,
    worker_id,
):
    with session_factory() as session:
        repository = ExperimentRepository(session)

        with pytest.raises(ValueError):
            repository.register_worker(instance_id, worker_id)


def test_worker_repository_rejects_invalid_status_and_naive_timestamps(
    session_factory,
):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        repository.register_worker("instance-d", "worker-d")

        with pytest.raises(ValueError, match="Unsupported worker status"):
            repository.update_worker_status("instance-d", "unknown")

        with pytest.raises(ValueError, match="timezone-aware"):
            repository.heartbeat_worker(
                "instance-d",
                now=datetime(2026, 12, 31),
            )

        with pytest.raises(ValueError, match="timezone-aware"):
            repository.register_worker(
                "instance-e",
                "worker-e",
                now=datetime(2026, 12, 31),
            )


@pytest.mark.parametrize("status", [None, "", "unknown", [], 123])
def test_worker_status_rejects_non_string_and_unsupported_values(
    session_factory,
    status,
):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        repository.register_worker("instance-invalid", "worker-invalid")

        with pytest.raises(ValueError, match="Unsupported worker status"):
            repository.update_worker_status("instance-invalid", status)


def test_worker_status_preserves_and_explicitly_clears_last_error(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        worker = repository.register_worker("instance-error", "worker-error")

        repository.update_worker_status(
            worker.instance_id, "busy", last_error="previous diagnostic"
        )
        repository.update_worker_status(worker.instance_id, "idle")
        assert worker.last_error == "previous diagnostic"

        repository.update_worker_status(worker.instance_id, "idle", last_error=None)
        assert worker.last_error is None
