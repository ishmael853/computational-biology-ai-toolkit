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
