import json

import pytest
from test_ai_benchmark_repeatability import build_report
from test_experiment_comparison import persist_completed_run

from bio_toolkit.experiment_comparison import compare_persisted_experiment_runs
from bio_toolkit.experiment_comparison_reporting import (
    COMPARISON_REPORT_SCHEMA_VERSION,
    create_experiment_comparison_report,
    save_experiment_comparison_report,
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


def build_comparison(session_factory):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Comparison reporting")

        persist_completed_run(
            repository,
            experiment.id,
            build_report(run_number=0),
            {"temperature": 0.2, "seed": 10},
        )
        persist_completed_run(
            repository,
            experiment.id,
            build_report(
                run_number=1,
                incorrect_case_ids={"DNA001"},
            ),
            {"temperature": 0.8, "seed": 20},
        )
        repository.create_run(experiment.id, "Ollama", "qwen2.5:3b")
        session.commit()

        return compare_persisted_experiment_runs(session, experiment.id)


def test_creates_versioned_comparison_report(session_factory):
    comparison = build_comparison(session_factory)

    report = create_experiment_comparison_report(comparison)

    assert report["schema_version"] == COMPARISON_REPORT_SCHEMA_VERSION
    assert report["report_type"] == "persisted_experiment_comparison"
    assert report["experiment"]["name"] == "Comparison reporting"
    assert report["comparison"]["model_count"] == 2
    assert len(report["comparison"]["model_comparison"]) == 2
    assert report["persistence"]["total_runs"] == 3
    assert report["persistence"]["excluded_by_status"] == {"pending": 1}


def test_preserves_dataset_and_configuration_details(session_factory):
    comparison = build_comparison(session_factory)

    report = create_experiment_comparison_report(comparison)

    assert report["comparison"]["dataset"] == comparison["dataset"]
    assert report["comparison"]["prompt_version"] == comparison["prompt_version"]

    for actual, expected in zip(
        report["comparison"]["model_comparison"],
        comparison["model_comparison"],
        strict=True,
    ):
        assert actual == expected


def test_report_contains_utc_generation_timestamp(session_factory):
    comparison = build_comparison(session_factory)

    report = create_experiment_comparison_report(comparison)

    assert report["generated_at_utc"].endswith("+00:00")


def test_rejects_non_dictionary_comparison():
    with pytest.raises(ValueError, match="Comparison result must be a dictionary"):
        create_experiment_comparison_report([])


def test_rejects_missing_comparison_fields():
    with pytest.raises(ValueError, match="missing required fields"):
        create_experiment_comparison_report({})


def test_rejects_model_count_mismatch(session_factory):
    comparison = build_comparison(session_factory)
    comparison["model_count"] = 3

    with pytest.raises(ValueError, match="Model count"):
        create_experiment_comparison_report(comparison)


def test_rejects_invalid_configuration_snapshot(session_factory):
    comparison = build_comparison(session_factory)
    comparison["model_comparison"][0]["configuration_snapshot"] = []

    with pytest.raises(ValueError, match="invalid configuration"):
        create_experiment_comparison_report(comparison)


def test_rejects_non_finite_report_values(session_factory):
    comparison = build_comparison(session_factory)
    comparison["model_comparison"][0]["accuracy_percentage"] = float("nan")

    with pytest.raises(ValueError, match="strict JSON"):
        create_experiment_comparison_report(comparison)


def test_saves_and_reloads_comparison_report(session_factory, tmp_path):
    comparison = build_comparison(session_factory)
    report = create_experiment_comparison_report(comparison)
    output_file = tmp_path / "reports" / "comparison.json"

    saved_path = save_experiment_comparison_report(report, output_file)

    assert saved_path.exists()

    with saved_path.open(encoding="utf-8") as file:
        loaded = json.load(file)

    assert loaded == report


def test_save_rejects_non_dictionary_report(tmp_path):
    with pytest.raises(ValueError, match="Report must be a dictionary"):
        save_experiment_comparison_report([], tmp_path / "report.json")


def test_save_rejects_non_finite_values(tmp_path):
    report = {"accuracy": float("inf")}

    with pytest.raises(ValueError, match="strict JSON"):
        save_experiment_comparison_report(report, tmp_path / "report.json")
