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


def test_recovers_only_runs_older_than_explicit_cutoff(session_factory):
    from datetime import UTC, datetime, timedelta

    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Interrupted run recovery")

        stale_pending = repository.create_run(experiment.id, "ollama", "model-a")
        stale_running = repository.create_run(experiment.id, "ollama", "model-b")
        active_running = repository.create_run(experiment.id, "ollama", "model-c")

        repository.transition_run(stale_running.id, "running")
        repository.transition_run(active_running.id, "running")

        cutoff = datetime.now(UTC) - timedelta(hours=1)
        stale_time = cutoff - timedelta(hours=1)

        stale_pending.started_at = stale_time
        stale_running.started_at = stale_time
        active_running.started_at = datetime.now(UTC)

        session.commit()

        recovered = repository.recover_stale_runs(cutoff=cutoff)

        assert {run.id for run in recovered} == {
            stale_pending.id,
            stale_running.id,
        }
        assert all(run.status == "failed" for run in recovered)
        assert all(run.completed_at is not None for run in recovered)
        assert all(
            run.execution_metadata["recovery_reason"] == "stale_run_recovery"
            for run in recovered
        )

        session.commit()

        assert repository.get_run(active_running.id).status == "running"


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

    cutoff = datetime.now(UTC)
    stale_time = cutoff - timedelta(hours=2)

    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Session restart recovery")
        run = repository.create_run(experiment.id, "ollama", "model-restart")
        repository.transition_run(run.id, "running")
        run.started_at = stale_time
        run_id = run.id
        session.commit()

    with session_factory() as recovery_session:
        repository = ExperimentRepository(recovery_session)
        recovered = repository.recover_stale_runs(cutoff=cutoff)
        assert len(recovered) == 1
        assert recovered[0].id == run_id
        recovery_session.commit()

    with session_factory() as verification_session:
        repository = ExperimentRepository(verification_session)
        stored_run = repository.get_run(run_id)
        assert stored_run is not None
        assert stored_run.status == "failed"
        assert stored_run.execution_metadata["recovery_reason"] == "stale_run_recovery"
        assert stored_run.completed_at is not None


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
