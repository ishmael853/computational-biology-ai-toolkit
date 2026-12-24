from datetime import UTC, datetime
from uuid import UUID

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from bio_toolkit.persistence.config import load_database_settings
from bio_toolkit.persistence.database import (
    create_database_engine,
    create_session_factory,
)
from bio_toolkit.persistence.models import Base, Experiment, ExperimentRun


@pytest.fixture
def session_factory():
    engine = create_database_engine(load_database_settings({"APP_ENV": "testing"}))
    Base.metadata.create_all(engine)
    yield create_session_factory(engine)
    engine.dispose()


def test_persists_experiment_and_multiple_runs(session_factory):
    with session_factory() as session:
        experiment = Experiment(name="DNA benchmark", configuration={"seed": 42})
        experiment.runs = [
            ExperimentRun(provider="ollama", model_name="model-a"),
            ExperimentRun(provider="ollama", model_name="model-a"),
        ]
        session.add(experiment)
        session.commit()
        experiment_id = experiment.id
        run_ids = [run.id for run in experiment.runs]

    with session_factory() as session:
        stored = session.get(Experiment, experiment_id)
        assert stored is not None
        assert stored.name == "DNA benchmark"
        assert stored.configuration == {"seed": 42}
        assert len(stored.runs) == 2
        assert all(isinstance(run_id, UUID) for run_id in run_ids)


def test_persists_run_report_and_metadata(session_factory):
    report = {"summary": {"passed": 8, "failed": 2}}
    metadata = {"duration_seconds": 12.5, "successful_generations": 10}
    with session_factory() as session:
        experiment = Experiment(name="Report persistence")
        run = ExperimentRun(
            provider="ollama",
            model_name="model-b",
            status="completed",
            report=report,
            execution_metadata=metadata,
            completed_at=datetime.now(UTC),
            duration_seconds=12.5,
        )
        experiment.runs.append(run)
        session.add(experiment)
        session.commit()
        run_id = run.id

    with session_factory() as session:
        stored = session.get(ExperimentRun, run_id)
        assert stored is not None
        assert stored.report == report
        assert stored.execution_metadata == metadata
        assert stored.status == "completed"
        assert stored.duration_seconds == 12.5


def test_experiment_and_run_timestamps_are_generated(session_factory):
    with session_factory() as session:
        experiment = Experiment(name="Timestamp test")
        experiment.runs.append(ExperimentRun(provider="ollama", model_name="model-c"))
        session.add(experiment)
        session.commit()
        assert experiment.created_at.tzinfo is not None
        assert experiment.updated_at.tzinfo is not None
        assert experiment.runs[0].started_at is None
        assert experiment.runs[0].attempt_count == 0
        assert experiment.runs[0].max_attempts == 3
        assert experiment.runs[0].available_at.tzinfo is not None


def test_rejects_invalid_run_status(session_factory):
    with session_factory() as session:
        experiment = Experiment(name="Invalid status test")
        experiment.runs.append(
            ExperimentRun(provider="ollama", model_name="model-d", status="unknown")
        )
        session.add(experiment)
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()


def test_deleting_experiment_deletes_its_runs(session_factory):
    with session_factory() as session:
        experiment = Experiment(name="Cascade test")
        experiment.runs.append(ExperimentRun(provider="ollama", model_name="model-e"))
        session.add(experiment)
        session.commit()
        experiment_id = experiment.id

    with session_factory() as session:
        experiment = session.get(Experiment, experiment_id)
        assert experiment is not None
        session.delete(experiment)
        session.commit()
        assert (
            session.execute(text("SELECT COUNT(*) FROM experiment_runs")).scalar_one()
            == 0
        )


def test_sqlite_enforces_database_level_cascade(session_factory):
    with session_factory() as session:
        experiment = Experiment(name="Database cascade test")
        experiment.runs.append(ExperimentRun(provider="ollama", model_name="model-f"))
        session.add(experiment)
        session.commit()
        experiment_id = experiment.id.hex

        session.execute(
            text("DELETE FROM experiments WHERE id = :id"),
            {"id": experiment_id},
        )
        assert (
            session.execute(text("SELECT COUNT(*) FROM experiments")).scalar_one() == 0
        )
        remaining_runs = session.execute(
            text("SELECT COUNT(*) FROM experiment_runs")
        ).scalar_one()

        assert remaining_runs == 0
