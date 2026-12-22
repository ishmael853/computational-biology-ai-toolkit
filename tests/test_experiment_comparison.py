from uuid import uuid4

import pytest
from test_ai_benchmark_repeatability import build_report

from bio_toolkit.experiment_comparison import compare_persisted_experiment_runs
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


def persist_completed_run(
    repository,
    experiment_id,
    report,
    configuration_snapshot=None,
    provider="Ollama",
):
    metadata = report["evaluation_metadata"]
    run = repository.create_run(
        experiment_id,
        provider=provider,
        model_name=metadata["model_name"],
        configuration_snapshot=configuration_snapshot or {},
        model_version=metadata.get("model_version"),
        dataset_name=metadata["dataset_name"],
        dataset_version=metadata["dataset_version"],
        prompt_version=metadata["prompt_version"],
    )
    repository.transition_run(run.id, "running")
    repository.transition_run(run.id, "completed", report=report)
    return run


def test_compares_completed_runs_and_preserves_configuration_identity(
    session_factory,
):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Model configuration comparison")

        first_report = build_report(run_number=0)
        second_report = build_report(
            run_number=1,
            incorrect_case_ids={"DNA001"},
            provider_error_ids={"DNA002"},
        )

        first_config = {"temperature": 0.1, "seed": 10}
        second_config = {"temperature": 0.8, "seed": 20}

        first_run = persist_completed_run(
            repository,
            experiment.id,
            first_report,
            first_config,
        )
        second_run = persist_completed_run(
            repository,
            experiment.id,
            second_report,
            second_config,
        )
        repository.create_run(experiment.id, "Ollama", "qwen2.5:3b")
        session.commit()

        result = compare_persisted_experiment_runs(session, experiment.id)

        assert result["model_count"] == 2
        assert len(result["model_comparison"]) == 2
        assert result["persistence"] == {
            "experiment_id": str(experiment.id),
            "experiment_name": "Model configuration comparison",
            "total_runs": 3,
            "completed_runs": 2,
            "excluded_runs": 1,
            "excluded_by_status": {"pending": 1},
            "distinct_model_configurations": 2,
        }

        rows_by_id = {
            item["persistence_run_id"]: item for item in result["model_comparison"]
        }
        assert rows_by_id[str(first_run.id)]["configuration_snapshot"] == first_config
        assert rows_by_id[str(second_run.id)]["configuration_snapshot"] == second_config


def test_keeps_repeated_model_runs_with_different_configurations(
    session_factory,
):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Repeated model configurations")

        first_run = persist_completed_run(
            repository,
            experiment.id,
            build_report(run_number=0),
            {"temperature": 0.2},
        )
        second_run = persist_completed_run(
            repository,
            experiment.id,
            build_report(run_number=1),
            {"temperature": 0.9},
        )
        session.commit()

        result = compare_persisted_experiment_runs(session, experiment.id)

        assert len(result["model_comparison"]) == 2
        assert {item["persistence_run_id"] for item in result["model_comparison"]} == {
            str(first_run.id),
            str(second_run.id),
        }
        assert result["persistence"]["distinct_model_configurations"] == 2


def test_rejects_missing_experiment(session_factory):
    with session_factory() as session:
        with pytest.raises(ValueError, match="Experiment does not exist"):
            compare_persisted_experiment_runs(session, uuid4())


def test_rejects_completed_run_with_invalid_report(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Invalid report")
        run = repository.create_run(experiment.id, "Ollama", "qwen2.5:3b")
        repository.transition_run(run.id, "running")
        repository.transition_run(run.id, "completed", report={})
        session.commit()

        with pytest.raises(ValueError, match="invalid evaluation metadata"):
            compare_persisted_experiment_runs(session, experiment.id)


def test_rejects_persisted_metadata_mismatch(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Metadata mismatch")

        persist_completed_run(
            repository,
            experiment.id,
            build_report(run_number=0),
            provider="DifferentProvider",
        )
        session.commit()

        with pytest.raises(ValueError, match="disagrees with its report"):
            compare_persisted_experiment_runs(session, experiment.id)


def test_requires_two_completed_runs(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Insufficient runs")
        persist_completed_run(
            repository,
            experiment.id,
            build_report(run_number=0),
        )
        session.commit()

        with pytest.raises(ValueError, match="At least two completed runs"):
            compare_persisted_experiment_runs(session, experiment.id)
