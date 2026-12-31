from uuid import uuid4

import pytest
from test_ai_benchmark_repeatability import build_report

from bio_toolkit.experiment_reproducibility import (
    analyze_experiment_reproducibility,
)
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
        configuration_snapshot=(
            configuration_snapshot if configuration_snapshot is not None else {}
        ),
        model_version=metadata.get("model_version"),
        dataset_name=metadata["dataset_name"],
        dataset_version=metadata["dataset_version"],
        prompt_version=metadata["prompt_version"],
    )
    repository.transition_run(run.id, "running")
    repository.transition_run(run.id, "completed", report=report)
    return run


def test_analyzes_repeated_runs_with_identical_configuration(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Reproducibility analysis")
        configuration = {"temperature": 0.2, "seed": 42}

        first = persist_completed_run(
            repository,
            experiment.id,
            build_report(run_number=0),
            configuration,
        )
        second = persist_completed_run(
            repository,
            experiment.id,
            build_report(run_number=1, incorrect_case_ids={"DNA001"}),
            configuration,
        )
        session.commit()

        result = analyze_experiment_reproducibility(session, experiment.id)

        assert result["group_count"] == 1
        assert result["analyzed_group_count"] == 1
        assert result["insufficient_group_count"] == 0

        group = result["groups"][0]
        assert group["status"] == "analyzed"
        assert group["run_count"] == 2
        assert set(group["persistence_run_ids"]) == {
            str(first.id),
            str(second.id),
        }
        assert group["analysis"]["accuracy"]["unstable"] is True
        assert {
            item["persistence_run_id"] for item in group["analysis"]["run_results"]
        } == {str(first.id), str(second.id)}


def test_groups_legacy_and_canonical_provider_identities_together(
    session_factory,
):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Provider identity compatibility")
        configuration = {"temperature": 0.0, "seed": 42}

        legacy_report = build_report(run_number=0)
        legacy_report["evaluation_metadata"]["provider"] = "GeminiAdapter"
        legacy_report["execution"]["provider"] = "GeminiAdapter"

        canonical_report = build_report(run_number=1)
        canonical_report["evaluation_metadata"]["provider"] = "gemini"
        canonical_report["execution"]["provider"] = "gemini"

        persist_completed_run(
            repository,
            experiment.id,
            legacy_report,
            configuration,
            provider="gemini",
        )
        persist_completed_run(
            repository,
            experiment.id,
            canonical_report,
            configuration,
            provider="gemini",
        )
        session.commit()

        result = analyze_experiment_reproducibility(session, experiment.id)

        assert result["group_count"] == 1
        assert result["analyzed_group_count"] == 1
        assert result["insufficient_group_count"] == 0
        assert result["groups"][0]["run_count"] == 2


def test_separates_different_configurations(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Configuration drift")

        persist_completed_run(
            repository,
            experiment.id,
            build_report(run_number=0),
            {"temperature": 0.2},
        )
        persist_completed_run(
            repository,
            experiment.id,
            build_report(run_number=1),
            {"temperature": 0.8},
        )
        session.commit()

        result = analyze_experiment_reproducibility(session, experiment.id)

        assert result["group_count"] == 2
        assert result["analyzed_group_count"] == 0
        assert result["insufficient_group_count"] == 2
        assert result["configuration_drift"] == {
            "distinct_configuration_count": 2,
            "changed_top_level_keys": ["temperature"],
        }
        assert all(
            group["status"] == "insufficient_runs" and group["analysis"] is None
            for group in result["groups"]
        )


def test_analyzes_each_configuration_group_independently(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Independent configurations")

        first_config = {"temperature": 0.2}
        second_config = {"temperature": 0.8}

        persist_completed_run(
            repository,
            experiment.id,
            build_report(run_number=0),
            first_config,
        )
        persist_completed_run(
            repository,
            experiment.id,
            build_report(run_number=1),
            first_config,
        )
        persist_completed_run(
            repository,
            experiment.id,
            build_report(run_number=2),
            second_config,
        )
        persist_completed_run(
            repository,
            experiment.id,
            build_report(run_number=3),
            second_config,
        )
        session.commit()

        result = analyze_experiment_reproducibility(session, experiment.id)

        assert result["group_count"] == 2
        assert result["analyzed_group_count"] == 2
        assert result["insufficient_group_count"] == 0
        assert all(group["analysis"]["run_count"] == 2 for group in result["groups"])


def test_excludes_incomplete_runs_and_counts_statuses(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Incomplete runs")

        persist_completed_run(
            repository,
            experiment.id,
            build_report(run_number=0),
        )
        repository.create_run(experiment.id, "Ollama", "qwen2.5:3b")
        session.commit()

        result = analyze_experiment_reproducibility(session, experiment.id)

        assert result["persistence"]["total_runs"] == 2
        assert result["persistence"]["completed_runs"] == 1
        assert result["persistence"]["excluded_runs"] == 1
        assert result["persistence"]["excluded_by_status"] == {"pending": 1}
        assert result["insufficient_group_count"] == 1


def test_reports_empty_configuration_drift_for_no_completed_runs(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("No completed runs")
        repository.create_run(experiment.id, "Ollama", "qwen2.5:3b")
        session.commit()

        result = analyze_experiment_reproducibility(session, experiment.id)

        assert result["group_count"] == 0
        assert result["configuration_drift"] == {
            "distinct_configuration_count": 0,
            "changed_top_level_keys": [],
        }


def test_rejects_missing_experiment(session_factory):
    with session_factory() as session:
        with pytest.raises(ValueError, match="Experiment does not exist"):
            analyze_experiment_reproducibility(session, uuid4())


def test_rejects_invalid_completed_report(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Invalid report")
        run = repository.create_run(experiment.id, "Ollama", "qwen2.5:3b")
        repository.transition_run(run.id, "running")
        repository.transition_run(run.id, "completed", report={})
        session.commit()

        with pytest.raises(
            ValueError, match="evaluation_metadata must be a dictionary"
        ):
            analyze_experiment_reproducibility(session, experiment.id)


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
            analyze_experiment_reproducibility(session, experiment.id)


def test_rejects_invalid_configuration_snapshot(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Invalid configuration")
        run = repository.create_run(experiment.id, "Ollama", "qwen2.5:3b")
        repository.transition_run(run.id, "running")
        repository.transition_run(
            run.id,
            "completed",
            report=build_report(run_number=0),
        )
        run.configuration_snapshot = ["not", "a", "dictionary"]
        session.commit()

        with pytest.raises(ValueError, match="invalid configuration snapshot"):
            analyze_experiment_reproducibility(session, experiment.id)


def test_groups_different_prompt_versions_separately(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Prompt version changes")

        persist_completed_run(
            repository,
            experiment.id,
            build_report(run_number=0, prompt_version="prompt-v1"),
        )
        persist_completed_run(
            repository,
            experiment.id,
            build_report(run_number=1, prompt_version="prompt-v2"),
        )
        session.commit()

        result = analyze_experiment_reproducibility(session, experiment.id)

        assert result["group_count"] == 2
        assert result["insufficient_group_count"] == 2


def test_uses_report_identity_when_legacy_persisted_metadata_is_null(
    session_factory,
):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Legacy metadata compatibility")

        for run_number, prompt_version in enumerate(("prompt-v1", "prompt-v2")):
            report = build_report(
                run_number=run_number,
                prompt_version=prompt_version,
            )
            run = repository.create_run(
                experiment.id,
                provider="Ollama",
                model_name="qwen2.5:3b",
                configuration_snapshot={"temperature": 0.2},
            )
            repository.transition_run(run.id, "running")
            repository.transition_run(run.id, "completed", report=report)

        session.commit()

        result = analyze_experiment_reproducibility(session, experiment.id)

        assert result["group_count"] == 2
        assert result["insufficient_group_count"] == 2
        assert {group["identity"]["prompt_version"] for group in result["groups"]} == {
            "prompt-v1",
            "prompt-v2",
        }
