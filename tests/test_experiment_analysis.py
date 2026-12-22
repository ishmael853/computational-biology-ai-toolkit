from uuid import uuid4

import pytest
from test_ai_benchmark_repeatability import build_report

from bio_toolkit.experiment_analysis import analyze_persisted_experiment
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


def persist_completed_run(repository, experiment_id, report, provider="Ollama"):
    metadata = report["evaluation_metadata"]
    run = repository.create_run(
        experiment_id,
        provider=provider,
        model_name=metadata["model_name"],
        model_version=metadata.get("model_version"),
        dataset_name=metadata["dataset_name"],
        dataset_version=metadata["dataset_version"],
        prompt_version=metadata["prompt_version"],
    )
    repository.transition_run(run.id, "running")
    repository.transition_run(run.id, "completed", report=report)
    return run


def test_analyzes_completed_runs_and_excludes_pending_runs(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Repeated DNA benchmark")

        first_report = build_report(run_number=0)
        second_report = build_report(
            run_number=1,
            incorrect_case_ids={"DNA001"},
            provider_error_ids={"DNA002"},
        )

        first_run = persist_completed_run(repository, experiment.id, first_report)
        second_run = persist_completed_run(repository, experiment.id, second_report)
        repository.create_run(experiment.id, "Ollama", "qwen2.5:3b")
        session.commit()

        result = analyze_persisted_experiment(session, experiment.id)

        assert result["run_count"] == 2
        assert result["persistence"] == {
            "experiment_id": str(experiment.id),
            "experiment_name": "Repeated DNA benchmark",
            "total_runs": 3,
            "completed_runs": 2,
            "excluded_runs": 1,
            "excluded_by_status": {"pending": 1},
        }
        assert {item["persistence_run_id"] for item in result["run_results"]} == {
            str(first_run.id),
            str(second_run.id),
        }
        assert result["accuracy"]["minimum"] < result["accuracy"]["maximum"]

        submitted = sum(
            report["execution"]["cases_submitted"]
            for report in (first_report, second_report)
        )
        successful = sum(
            report["execution"]["successful_generations"]
            for report in (first_report, second_report)
        )
        assert result["operational_reliability"][
            "generation_success_rate_percentage"
        ] == round(successful / submitted * 100, 6)
        assert (
            result["operational_reliability"]["generation_success_rate_percentage"]
            < 100
        )


def test_rejects_missing_experiment(session_factory):
    with session_factory() as session:
        with pytest.raises(ValueError, match="Experiment does not exist"):
            analyze_persisted_experiment(session, uuid4())


def test_rejects_completed_run_with_invalid_report(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Invalid report")
        run = repository.create_run(experiment.id, "Ollama", "qwen2.5:3b")
        repository.transition_run(run.id, "running")
        repository.transition_run(run.id, "completed", report={})
        session.commit()

        with pytest.raises(ValueError, match="invalid evaluation metadata"):
            analyze_persisted_experiment(session, experiment.id)


def test_rejects_persisted_metadata_mismatch(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Metadata mismatch")

        report = build_report(run_number=0)
        persist_completed_run(
            repository,
            experiment.id,
            report,
            provider="DifferentProvider",
        )
        session.commit()

        with pytest.raises(ValueError, match="disagrees with its report"):
            analyze_persisted_experiment(session, experiment.id)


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
            analyze_persisted_experiment(session, experiment.id)
