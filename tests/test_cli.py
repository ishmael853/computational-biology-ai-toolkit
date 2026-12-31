import json
from pathlib import Path
from typing import Literal

import pytest

from bio_toolkit import cli


@pytest.fixture
def sample_report() -> dict:
    return {
        "evaluation_metadata": {
            "evaluated_at_utc": "2026-12-07T00:00:00+00:00",
        },
        "summary": {
            "total_tests": 10,
            "passed": 8,
            "failed": 2,
            "score_percentage": 80.0,
            "missing_responses": 0,
        },
        "execution": {
            "provider": "Ollama",
            "model_name": "qwen2.5:1.5b",
            "prompt_version": "gc-content-v2",
        },
    }


@pytest.fixture
def sample_repeatability_report() -> dict:
    return {
        "model": {
            "provider": "Ollama",
            "model_name": "qwen2.5:1.5b",
        },
        "run_count": 2,
        "accuracy": {
            "mean": 80.0,
            "median": 80.0,
            "minimum": 70.0,
            "maximum": 90.0,
            "range": 20.0,
        },
    }


def test_build_parser_defaults() -> None:
    args = cli.build_parser().parse_args([])

    assert args.command is None
    assert args.provider == "gemini"
    assert args.model is None
    assert args.dataset is None
    assert args.output is None
    assert args.timeout is None
    assert args.prompt_version == "gc-content-v2"


def test_build_parser_accepts_custom_arguments() -> None:
    args = cli.build_parser().parse_args(
        [
            "--provider",
            "ollama",
            "--model",
            "test-model",
            "--dataset",
            "custom_dataset.json",
            "--output",
            "reports/result.json",
            "--timeout",
            "60",
            "--prompt-version",
            "test-v1",
            "--log-level",
            "DEBUG",
        ]
    )

    assert args.command is None
    assert args.provider == "ollama"
    assert args.model == "test-model"
    assert args.dataset == Path("custom_dataset.json")
    assert args.output == Path("reports/result.json")
    assert args.timeout == 60
    assert args.prompt_version == "test-v1"
    assert args.log_level == "DEBUG"


def test_build_parser_accepts_repeatability_arguments() -> None:
    args = cli.build_parser().parse_args(
        [
            "repeatability",
            "--input",
            "reports/run1.json",
            "reports/run2.json",
            "--output",
            "reports/repeatability.json",
        ]
    )

    assert args.command == "repeatability"
    assert args.input == [
        Path("reports/run1.json"),
        Path("reports/run2.json"),
    ]
    assert args.repeatability_output == Path("reports/repeatability.json")


def test_build_parser_accepts_compare_arguments() -> None:
    experiment_id = "12345678-1234-5678-1234-567812345678"
    args = cli.build_parser().parse_args(
        [
            "compare",
            "--experiment-id",
            experiment_id,
            "--output",
            "reports/comparison.json",
            "--json",
        ]
    )

    assert args.command == "compare"
    assert str(args.experiment_id) == experiment_id
    assert args.comparison_output == Path("reports/comparison.json")
    assert args.json_output is True


def test_build_parser_requires_compare_experiment_id() -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.build_parser().parse_args(["compare"])

    assert exc_info.value.code == 2


def test_build_parser_rejects_invalid_compare_experiment_id() -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.build_parser().parse_args(["compare", "--experiment-id", "not-a-uuid"])

    assert exc_info.value.code == 2


def test_main_runs_benchmark_successfully(
    monkeypatch: pytest.MonkeyPatch,
    sample_report: dict,
    capsys: pytest.CaptureFixture[str],
) -> None:
    provider = object()
    captured: dict = {}

    def fake_create_provider(provider_name: str) -> object:
        captured["provider_name"] = provider_name
        return provider

    def fake_run_ai_benchmark(**kwargs: object) -> dict:
        captured.update(kwargs)
        return sample_report

    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)
    monkeypatch.setattr(cli, "create_provider", fake_create_provider)
    monkeypatch.setattr(cli, "run_ai_benchmark", fake_run_ai_benchmark)

    result = cli.main(
        [
            "--provider",
            "ollama",
            "--model",
            "test-model",
            "--timeout",
            "60",
        ]
    )

    output = capsys.readouterr().out

    assert result == 0
    assert captured["provider_name"] == "ollama"
    assert captured["provider"] is provider
    assert captured["model_name"] == "test-model"
    assert captured["timeout"] == 60
    assert "AI benchmark completed successfully." in output
    assert "Score:             80.0%" in output


def test_main_uses_gemini_defaults_when_not_explicitly_overridden(
    monkeypatch: pytest.MonkeyPatch,
    sample_report: dict,
    capsys: pytest.CaptureFixture[str],
) -> None:
    provider = object()
    captured: dict = {}

    def fake_create_provider(provider_name: str) -> object:
        captured["provider_name"] = provider_name
        return provider

    def fake_run_ai_benchmark(**kwargs: object) -> dict:
        captured.update(kwargs)
        return sample_report

    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)
    monkeypatch.setattr(cli, "create_provider", fake_create_provider)
    monkeypatch.setattr(cli, "run_ai_benchmark", fake_run_ai_benchmark)

    result = cli.main(["--provider", "gemini"])

    capsys.readouterr()

    assert result == 0
    assert captured["provider_name"] == "gemini"
    assert captured["provider"] is provider
    assert captured["model_name"] == cli.settings.gemini_model
    assert captured["timeout"] == cli.settings.gemini_timeout


def test_main_displays_report_output_path(
    monkeypatch: pytest.MonkeyPatch,
    sample_report: dict,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)
    monkeypatch.setattr(cli, "create_provider", lambda name: object())
    monkeypatch.setattr(
        cli,
        "run_ai_benchmark",
        lambda **kwargs: sample_report,
    )

    result = cli.main(["--output", "reports/result.json"])

    output = capsys.readouterr().out

    assert result == 0
    assert str(Path("reports/result.json")) in output


def test_main_runs_repeatability_analysis_successfully(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sample_report: dict,
    sample_repeatability_report: dict,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_paths = [
        tmp_path / "run1.json",
        tmp_path / "run2.json",
    ]

    for input_path in input_paths:
        input_path.write_text(
            json.dumps(sample_report),
            encoding="utf-8",
        )

    output_path = tmp_path / "results" / "repeatability.json"
    captured: dict = {}

    def fake_analyze(reports: list[dict]) -> dict:
        captured["reports"] = reports
        return sample_repeatability_report

    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)
    monkeypatch.setattr(
        cli,
        "analyze_ai_benchmark_repeatability",
        fake_analyze,
    )

    result = cli.main(
        [
            "repeatability",
            "--input",
            str(input_paths[0]),
            str(input_paths[1]),
            "--output",
            str(output_path),
        ]
    )

    output = capsys.readouterr().out

    assert result == 0
    assert captured["reports"] == [sample_report, sample_report]
    assert output_path.exists()
    assert json.loads(output_path.read_text(encoding="utf-8")) == (
        sample_repeatability_report
    )
    assert "AI benchmark repeatability analysis completed." in output
    assert "Runs analyzed:     2" in output
    assert "Mean accuracy:     80.0%" in output
    assert str(output_path) in output


def test_main_repeatability_rejects_non_object_input(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "invalid.json"
    input_path.write_text(json.dumps([]), encoding="utf-8")

    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)

    result = cli.main(
        [
            "repeatability",
            "--input",
            str(input_path),
            "--output",
            str(tmp_path / "repeatability.json"),
        ]
    )

    assert result == 1


def test_main_repeatability_returns_error_for_invalid_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "invalid.json"
    input_path.write_text("{invalid json", encoding="utf-8")

    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)

    result = cli.main(
        [
            "repeatability",
            "--input",
            str(input_path),
            "--output",
            str(tmp_path / "repeatability.json"),
        ]
    )

    assert result == 1


def test_main_repeatability_returns_error_when_analysis_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    input_paths = [
        tmp_path / "run1.json",
        tmp_path / "run2.json",
    ]

    for input_path in input_paths:
        input_path.write_text("{}", encoding="utf-8")

    def fail_analysis(reports: list[dict]) -> dict:
        raise ValueError("Incompatible benchmark reports.")

    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)
    monkeypatch.setattr(
        cli,
        "analyze_ai_benchmark_repeatability",
        fail_analysis,
    )

    result = cli.main(
        [
            "repeatability",
            "--input",
            str(input_paths[0]),
            str(input_paths[1]),
            "--output",
            str(tmp_path / "repeatability.json"),
        ]
    )

    assert result == 1


def test_main_returns_error_when_benchmark_fails(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)
    monkeypatch.setattr(cli, "create_provider", lambda name: object())

    def fail_benchmark(**kwargs: object) -> dict:
        raise ValueError("Invalid benchmark configuration.")

    monkeypatch.setattr(cli, "run_ai_benchmark", fail_benchmark)

    with caplog.at_level("ERROR"):
        result = cli.main([])

    assert result == 1
    assert "Invalid benchmark configuration." in caplog.text


def test_main_returns_error_when_provider_creation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)

    def fail_provider(name: str) -> object:
        raise ValueError("Unsupported AI provider.")

    monkeypatch.setattr(cli, "create_provider", fail_provider)

    assert cli.main([]) == 1


def test_main_rejects_invalid_provider() -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--provider", "unsupported"])

    assert exc_info.value.code == 2


def test_main_requires_repeatability_input_and_output() -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["repeatability"])

    assert exc_info.value.code == 2


def test_build_parser_accepts_health_command() -> None:
    args = cli.build_parser().parse_args(["health"])

    assert args.command == "health"
    assert args.provider == "gemini"
    assert args.model is None
    assert args.timeout is None


@pytest.mark.parametrize(
    ("status", "expected_exit_code"),
    [
        ("ready", 0),
        ("degraded", 1),
        ("unavailable", 1),
    ],
)
def test_main_health_reports_readiness(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: Literal["ready", "degraded", "unavailable"],
    expected_exit_code: int,
) -> None:
    from bio_toolkit.provider_interface import ProviderReadiness

    readiness = ProviderReadiness(
        provider="Ollama",
        model_name="qwen2.5:1.5b",
        status=status,
        service_available=status != "unavailable",
        model_available={
            "ready": True,
            "degraded": False,
            "unavailable": None,
        }[status],
        message=f"Readiness status: {status}.",
    )

    captured: dict = {}

    def fake_check_provider_readiness(
        model_name: str,
        timeout: int,
    ) -> ProviderReadiness:
        captured["model_name"] = model_name
        captured["timeout"] = timeout
        return readiness

    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)
    monkeypatch.setattr(
        cli,
        "check_provider_readiness",
        fake_check_provider_readiness,
    )

    result = cli.main(
        [
            "--model",
            "qwen2.5:1.5b",
            "--timeout",
            "30",
            "health",
        ]
    )

    output = capsys.readouterr().out
    parsed_output = json.loads(output)

    assert result == expected_exit_code
    assert captured["model_name"] == "qwen2.5:1.5b"
    assert captured["timeout"] == 30
    assert parsed_output["provider"] == "Ollama"
    assert parsed_output["model_name"] == "qwen2.5:1.5b"
    assert parsed_output["status"] == status
    assert parsed_output["service_available"] == readiness.service_available
    assert parsed_output["model_available"] == readiness.model_available
    assert parsed_output["message"] == readiness.message


def test_main_health_returns_error_when_readiness_check_fails(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)

    def fail_readiness(**kwargs: object) -> None:
        raise ValueError("Readiness configuration failed.")

    monkeypatch.setattr(cli, "check_provider_readiness", fail_readiness)

    with caplog.at_level("ERROR"):
        result = cli.main(["health"])

    assert result == 1
    assert "Readiness configuration failed." in caplog.text


def test_main_health_does_not_create_provider_or_run_benchmark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from bio_toolkit.provider_interface import ProviderReadiness

    readiness = ProviderReadiness(
        provider="Ollama",
        model_name="qwen2.5:1.5b",
        status="ready",
        service_available=True,
        model_available=True,
        message="Ollama is ready.",
    )

    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)
    monkeypatch.setattr(
        cli,
        "check_provider_readiness",
        lambda **kwargs: readiness,
    )

    def unexpected_call(*args: object, **kwargs: object) -> None:
        pytest.fail("Health check must not run a benchmark or create a provider.")

    monkeypatch.setattr(cli, "create_provider", unexpected_call)
    monkeypatch.setattr(cli, "run_ai_benchmark", unexpected_call)

    assert cli.main(["health"]) == 0


@pytest.fixture
def history_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    from bio_toolkit.persistence.config import load_database_settings
    from bio_toolkit.persistence.database import create_database_engine
    from bio_toolkit.persistence.models import Base

    database_path = tmp_path / "history.db"
    database_url = f"sqlite:///{database_path.as_posix()}"

    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv("DATABASE_URL", database_url)

    engine = create_database_engine(
        load_database_settings(
            {
                "APP_ENV": "testing",
                "DATABASE_URL": database_url,
            }
        )
    )
    try:
        Base.metadata.create_all(engine)
    finally:
        engine.dispose()

    return database_url


@pytest.fixture
def history_records(history_database: str) -> tuple[str, str]:
    from bio_toolkit.persistence.config import load_database_settings
    from bio_toolkit.persistence.database import (
        create_database_engine,
        create_session_factory,
    )
    from bio_toolkit.persistence.repository import ExperimentRepository

    engine = create_database_engine(load_database_settings())
    try:
        session_factory = create_session_factory(engine)
        with session_factory() as session:
            repository = ExperimentRepository(session)
            experiment = repository.create_experiment(
                name="DNA benchmark",
                description="History retrieval test",
                configuration={"dataset": "dna-v1"},
            )
            run = repository.create_run(
                experiment_id=experiment.id,
                provider="Ollama",
                model_name="qwen2.5:1.5b",
                dataset_name="dna-validation",
                dataset_version="1.0",
                prompt_version="gc-content-v2",
            )
            session.commit()
            return str(experiment.id), str(run.id)
    finally:
        engine.dispose()


def test_experiments_json_output(
    history_database: str,
    history_records: tuple[str, str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    experiment_id, _ = history_records

    assert cli.main(["experiments", "--json"]) == 0

    records = json.loads(capsys.readouterr().out)
    assert len(records) == 1
    assert records[0]["id"] == experiment_id
    assert records[0]["name"] == "DNA benchmark"


def test_experiments_human_readable_output(
    history_database: str,
    history_records: tuple[str, str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["experiments"]) == 0

    output = capsys.readouterr().out
    assert "Experiment history" in output
    assert "DNA benchmark" in output
    assert history_records[0] in output


def test_runs_json_output(
    history_database: str,
    history_records: tuple[str, str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    experiment_id, run_id = history_records

    assert cli.main(["runs", "--experiment-id", experiment_id, "--json"]) == 0

    records = json.loads(capsys.readouterr().out)
    assert len(records) == 1
    assert records[0]["id"] == run_id
    assert records[0]["experiment_id"] == experiment_id
    assert records[0]["provider"] == "Ollama"
    assert records[0]["model_name"] == "qwen2.5:1.5b"
    assert records[0]["dataset_name"] == "dna-validation"


def test_runs_missing_experiment_returns_error(
    history_database: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_id = "12345678-1234-5678-1234-567812345678"

    assert cli.main(["runs", "--experiment-id", missing_id]) == 1
    assert missing_id in capsys.readouterr().out


def test_experiments_pagination(
    history_database: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from datetime import UTC, datetime

    from bio_toolkit.persistence.config import load_database_settings
    from bio_toolkit.persistence.database import (
        create_database_engine,
        create_session_factory,
    )
    from bio_toolkit.persistence.repository import ExperimentRepository

    engine = create_database_engine(load_database_settings())
    try:
        with create_session_factory(engine)() as session:
            repository = ExperimentRepository(session)
            first = repository.create_experiment("First experiment")
            second = repository.create_experiment("Second experiment")
            first.created_at = datetime(2026, 1, 1, tzinfo=UTC)
            second.created_at = datetime(2026, 1, 2, tzinfo=UTC)
            session.commit()
            first_id = str(first.id)

        assert cli.main(["experiments", "--limit", "1", "--offset", "1", "--json"]) == 0

        records = json.loads(capsys.readouterr().out)
        assert len(records) == 1
        assert records[0]["id"] == first_id
    finally:
        engine.dispose()


@pytest.mark.parametrize(
    "arguments",
    [
        ["experiments", "--limit", "0"],
        ["experiments", "--limit", "-1"],
        ["experiments", "--offset", "-1"],
        ["runs", "--experiment-id", "not-a-uuid"],
        ["runs"],
    ],
)
def test_history_commands_reject_invalid_arguments(
    arguments: list[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        cli.build_parser().parse_args(arguments)

    assert error.value.code == 2


@pytest.mark.parametrize(
    ("command", "expected_exit_code"),
    [
        (["experiments"], 0),
        (
            ["runs", "--experiment-id", "12345678-1234-5678-1234-567812345678"],
            1,
        ),
    ],
)
def test_history_commands_do_not_initialize_ai_provider(
    command: list[str],
    expected_exit_code: int,
    history_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_call(*args: object, **kwargs: object) -> None:
        pytest.fail("History commands must not initialize or execute AI benchmarks.")

    monkeypatch.setattr(cli, "create_provider", unexpected_call)
    monkeypatch.setattr(cli, "run_ai_benchmark", unexpected_call)

    assert cli.main(command) == expected_exit_code


def test_experiments_handles_missing_database_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_url = f"sqlite:///{(tmp_path / 'missing-schema.db').as_posix()}"
    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv("DATABASE_URL", database_url)

    assert cli.main(["experiments"]) == 1


@pytest.fixture
def comparison_history_records(history_database: str) -> str:
    from bio_toolkit.persistence.config import load_database_settings
    from bio_toolkit.persistence.database import (
        create_database_engine,
        create_session_factory,
    )
    from bio_toolkit.persistence.repository import ExperimentRepository
    from tests.test_ai_benchmark_repeatability import build_report

    engine = create_database_engine(load_database_settings())
    try:
        session_factory = create_session_factory(engine)
        with session_factory() as session:
            repository = ExperimentRepository(session)
            experiment = repository.create_experiment(
                name="CLI comparison test",
                description="Persisted comparison CLI integration",
            )

            for run_number in range(2):
                report = build_report(run_number=run_number)
                metadata = report["evaluation_metadata"]
                run = repository.create_run(
                    experiment.id,
                    provider=metadata["provider"],
                    model_name=metadata["model_name"],
                    model_version=metadata.get("model_version"),
                    dataset_name=metadata["dataset_name"],
                    dataset_version=metadata["dataset_version"],
                    prompt_version=metadata["prompt_version"],
                    configuration_snapshot={"seed": run_number},
                )
                repository.transition_run(run.id, "running")
                repository.transition_run(run.id, "completed", report=report)

            session.commit()
            return str(experiment.id)
    finally:
        engine.dispose()


def test_compare_cli_json_output_and_report_file(
    history_database: str,
    comparison_history_records: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)
    output_path = tmp_path / "reports" / "comparison.json"

    result = cli.main(
        [
            "compare",
            "--experiment-id",
            comparison_history_records,
            "--output",
            str(output_path),
            "--json",
        ]
    )

    output = capsys.readouterr().out
    report = json.loads(output)
    saved_report = json.loads(output_path.read_text(encoding="utf-8"))

    assert result == 0
    assert report == saved_report
    assert report["schema_version"] == "1.0"
    assert report["report_type"] == "persisted_experiment_comparison"
    assert report["experiment"]["id"] == comparison_history_records
    assert report["persistence"]["completed_runs"] == 2
    assert report["comparison"]["model_count"] == 2


def test_compare_cli_human_readable_output(
    history_database: str,
    comparison_history_records: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)

    result = cli.main(["compare", "--experiment-id", comparison_history_records])

    output = capsys.readouterr().out

    assert result == 0
    assert "Persisted experiment comparison" in output
    assert "CLI comparison test" in output
    assert "Completed runs:   2" in output
    assert "Model results:    2" in output


def test_compare_cli_does_not_initialize_ai_provider(
    history_database: str,
    comparison_history_records: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)

    def unexpected_call(*args: object, **kwargs: object) -> None:
        pytest.fail("Compare must not initialize an AI provider or run a benchmark.")

    monkeypatch.setattr(cli, "create_provider", unexpected_call)
    monkeypatch.setattr(cli, "run_ai_benchmark", unexpected_call)

    assert cli.main(["compare", "--experiment-id", comparison_history_records]) == 0


def test_compare_cli_missing_experiment_returns_error(
    history_database: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)
    missing_id = "12345678-1234-5678-1234-567812345678"

    with caplog.at_level("ERROR"):
        result = cli.main(["compare", "--experiment-id", missing_id])

    assert result == 1
    assert "Experiment does not exist" in caplog.text


def test_compare_cli_requires_two_completed_runs(
    history_database: str,
    history_records: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(cli, "configure_logging", lambda **kwargs: None)
    experiment_id, _ = history_records

    with caplog.at_level("ERROR"):
        result = cli.main(["compare", "--experiment-id", experiment_id])

    assert result == 1
    assert "At least two completed runs" in caplog.text


def test_history_disposes_engine_when_session_setup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy.exc import SQLAlchemyError

    from bio_toolkit.persistence import database

    class EngineStub:
        disposed = False

        def dispose(self) -> None:
            self.disposed = True

    engine = EngineStub()
    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv("DATABASE_URL", "sqlite://")

    monkeypatch.setattr(
        database,
        "create_database_engine",
        lambda settings: engine,
    )

    def fail_session_factory(engine: object) -> object:
        raise SQLAlchemyError("Simulated database failure.")

    monkeypatch.setattr(
        database,
        "create_session_factory",
        fail_session_factory,
    )

    with pytest.raises(ValueError, match="Could not read experiment history"):
        cli._read_history_records(limit=10, offset=0)

    assert engine.disposed is True


def test_comparison_disposes_engine_when_session_setup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from argparse import Namespace
    from uuid import UUID

    from sqlalchemy.exc import SQLAlchemyError

    from bio_toolkit.persistence import database

    class EngineStub:
        disposed = False

        def dispose(self) -> None:
            self.disposed = True

    engine = EngineStub()
    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv("DATABASE_URL", "sqlite://")

    monkeypatch.setattr(
        database,
        "create_database_engine",
        lambda settings: engine,
    )

    def fail_session_factory(engine: object) -> object:
        raise SQLAlchemyError("Simulated database failure.")

    monkeypatch.setattr(
        database,
        "create_session_factory",
        fail_session_factory,
    )

    args = Namespace(
        experiment_id=UUID("12345678-1234-5678-1234-567812345678"),
        comparison_output=None,
        json_output=False,
    )

    with pytest.raises(ValueError, match="Could not compare persisted experiment runs"):
        cli._run_experiment_comparison(args)

    assert engine.disposed is True


def test_build_parser_accepts_worker_defaults() -> None:
    args = cli.build_parser().parse_args(["worker"])
    assert args.command == "worker"
    assert args.worker_id is None
    assert args.lease_seconds == 300
    assert args.poll_interval == 5
    assert args.heartbeat_interval == 10
    assert args.once is False


def test_build_parser_accepts_custom_worker_arguments() -> None:
    args = cli.build_parser().parse_args(
        [
            "worker",
            "--worker-id",
            "research-worker-1",
            "--lease-seconds",
            "120",
            "--poll-interval",
            "2",
            "--heartbeat-interval",
            "3",
            "--once",
        ]
    )
    assert args.worker_id == "research-worker-1"
    assert args.lease_seconds == 120
    assert args.poll_interval == 2
    assert args.heartbeat_interval == 3
    assert args.once is True


@pytest.mark.parametrize(
    "arguments",
    [
        ["worker", "--lease-seconds", "0"],
        ["worker", "--lease-seconds", "-1"],
        ["worker", "--poll-interval", "0"],
        ["worker", "--poll-interval", "-1"],
        ["worker", "--heartbeat-interval", "0"],
        ["worker", "--heartbeat-interval", "-1"],
    ],
)
def test_build_parser_rejects_invalid_worker_arguments(
    arguments: list[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.build_parser().parse_args(arguments)
    assert exc_info.value.code == 2


def _install_worker_monitor_stub(
    monkeypatch: pytest.MonkeyPatch,
    worker_module: object,
) -> type:
    class MonitorStub:
        instances: list = []

        def __init__(
            self,
            session_factory: object,
            worker_id: str,
            heartbeat_interval_seconds: float = 10.0,
        ) -> None:
            self.session_factory = session_factory
            self.worker_id = worker_id
            self.heartbeat_interval_seconds = heartbeat_interval_seconds
            self.started = False
            self.stopped = False
            type(self).instances.append(self)

        def start(self) -> None:
            self.started = True

        def stop(self) -> None:
            self.stopped = True

    monkeypatch.setattr(worker_module, "WorkerMonitor", MonitorStub)
    return MonitorStub


def test_worker_once_processes_run_and_disposes_engine(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from argparse import Namespace

    from bio_toolkit import worker as worker_module
    from bio_toolkit.persistence import database, repository

    monitor_stub = _install_worker_monitor_stub(monkeypatch, worker_module)

    class EngineStub:
        disposed = False

        def dispose(self) -> None:
            self.disposed = True

    class SessionStub:
        committed = False

        def __enter__(self):
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def commit(self) -> None:
            self.committed = True

    class WorkerStub:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def run_once(self) -> str:
            return "completed"

    engine = EngineStub()
    session = SessionStub()
    recovered: list[object] = []

    monkeypatch.setattr(database, "create_database_engine", lambda settings: engine)
    monkeypatch.setattr(
        database,
        "create_session_factory",
        lambda engine: lambda: session,
    )
    monkeypatch.setattr(
        repository.ExperimentRepository,
        "recover_stale_runs",
        lambda self, now: recovered,
    )
    monkeypatch.setattr(worker_module, "ExperimentWorker", WorkerStub)

    args = Namespace(
        worker_id="test-worker",
        lease_seconds=300,
        poll_interval=5,
        heartbeat_interval=4,
        once=True,
    )

    assert cli._run_worker(args) == 0
    assert session.committed is True
    assert engine.disposed is True
    assert len(monitor_stub.instances) == 1
    assert monitor_stub.instances[0].heartbeat_interval_seconds == 4
    assert monitor_stub.instances[0].started is True
    assert monitor_stub.instances[0].stopped is True
    assert "status=completed" in capsys.readouterr().out


def test_worker_once_empty_queue_disposes_engine(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from argparse import Namespace

    from bio_toolkit import worker as worker_module
    from bio_toolkit.persistence import database, repository

    monitor_stub = _install_worker_monitor_stub(monkeypatch, worker_module)

    class EngineStub:
        disposed = False

        def dispose(self) -> None:
            self.disposed = True

    class SessionStub:
        def __enter__(self):
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def commit(self) -> None:
            pass

    class WorkerStub:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def run_once(self) -> None:
            return None

    engine = EngineStub()
    monkeypatch.setattr(database, "create_database_engine", lambda settings: engine)
    monkeypatch.setattr(
        database,
        "create_session_factory",
        lambda engine: lambda: SessionStub(),
    )
    monkeypatch.setattr(
        repository.ExperimentRepository,
        "recover_stale_runs",
        lambda self, now: [],
    )
    monkeypatch.setattr(worker_module, "ExperimentWorker", WorkerStub)

    args = Namespace(
        worker_id=None,
        lease_seconds=300,
        poll_interval=5,
        once=True,
    )

    assert cli._run_worker(args) == 0
    assert engine.disposed is True
    assert monitor_stub.instances[0].started is True
    assert monitor_stub.instances[0].stopped is True
    assert "No queued experiment runs available." in capsys.readouterr().out


def test_worker_continuous_mode_stops_gracefully_on_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from argparse import Namespace

    from bio_toolkit import worker as worker_module
    from bio_toolkit.persistence import database, repository

    monitor_stub = _install_worker_monitor_stub(monkeypatch, worker_module)

    class EngineStub:
        disposed = False

        def dispose(self) -> None:
            self.disposed = True

    class SessionStub:
        def __enter__(self):
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def commit(self) -> None:
            pass

    class WorkerStub:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.calls = 0

        def run_once(self) -> str | None:
            self.calls += 1
            return "completed" if self.calls == 1 else None

    engine = EngineStub()
    monkeypatch.setattr(database, "create_database_engine", lambda settings: engine)
    monkeypatch.setattr(
        database,
        "create_session_factory",
        lambda engine: lambda: SessionStub(),
    )
    monkeypatch.setattr(
        repository.ExperimentRepository,
        "recover_stale_runs",
        lambda self, now: [],
    )
    monkeypatch.setattr(worker_module, "ExperimentWorker", WorkerStub)

    class EventStub:
        def is_set(self) -> bool:
            return False

        def wait(self, timeout: float | None = None) -> bool:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "Event", EventStub)

    args = Namespace(
        worker_id="continuous-worker",
        lease_seconds=300,
        poll_interval=5,
        once=False,
    )

    assert cli._run_worker(args) == 0
    assert engine.disposed is True
    assert monitor_stub.instances[0].started is True
    assert monitor_stub.instances[0].stopped is True
    output = capsys.readouterr().out
    assert "status=completed" in output
    assert "Worker stopped. Runs processed: 1" in output


def test_worker_sigterm_finishes_current_run_and_restores_handler(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import signal
    from argparse import Namespace

    from bio_toolkit import worker as worker_module
    from bio_toolkit.persistence import database, repository

    monitor_stub = _install_worker_monitor_stub(monkeypatch, worker_module)

    class EngineStub:
        disposed = False

        def dispose(self) -> None:
            self.disposed = True

    class SessionStub:
        def __enter__(self):
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def commit(self) -> None:
            pass

    class WorkerStub:
        calls = 0

        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def run_once(self) -> str:
            type(self).calls += 1
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            return "completed"

    engine = EngineStub()
    original_handler = signal.getsignal(signal.SIGTERM)

    monkeypatch.setattr(database, "create_database_engine", lambda settings: engine)
    monkeypatch.setattr(
        database,
        "create_session_factory",
        lambda engine: lambda: SessionStub(),
    )
    monkeypatch.setattr(
        repository.ExperimentRepository,
        "recover_stale_runs",
        lambda self, now: [],
    )
    monkeypatch.setattr(worker_module, "ExperimentWorker", WorkerStub)

    args = Namespace(
        worker_id="active-sigterm-worker",
        lease_seconds=300,
        poll_interval=5,
        once=False,
    )

    assert cli._run_worker(args) == 0
    assert WorkerStub.calls == 1
    assert engine.disposed is True
    assert monitor_stub.instances[0].started is True
    assert monitor_stub.instances[0].stopped is True
    assert signal.getsignal(signal.SIGTERM) is original_handler
    output = capsys.readouterr().out
    assert "status=completed" in output
    assert "Worker stopped. Runs processed: 1" in output


def test_worker_sigterm_interrupts_idle_poll_and_restores_handler(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import signal
    from argparse import Namespace

    from bio_toolkit import worker as worker_module
    from bio_toolkit.persistence import database, repository

    monitor_stub = _install_worker_monitor_stub(monkeypatch, worker_module)

    class EngineStub:
        disposed = False

        def dispose(self) -> None:
            self.disposed = True

    class SessionStub:
        def __enter__(self):
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def commit(self) -> None:
            pass

    class EventStub:
        def __init__(self) -> None:
            self.requested = False

        def is_set(self) -> bool:
            return self.requested

        def set(self) -> None:
            self.requested = True

        def wait(self, timeout: float | None = None) -> bool:
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            return self.requested

    class WorkerStub:
        calls = 0

        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def run_once(self) -> None:
            type(self).calls += 1
            return None

    engine = EngineStub()
    original_handler = signal.getsignal(signal.SIGTERM)

    monkeypatch.setattr(cli, "Event", EventStub)
    monkeypatch.setattr(database, "create_database_engine", lambda settings: engine)
    monkeypatch.setattr(
        database,
        "create_session_factory",
        lambda engine: lambda: SessionStub(),
    )
    monkeypatch.setattr(
        repository.ExperimentRepository,
        "recover_stale_runs",
        lambda self, now: [],
    )
    monkeypatch.setattr(worker_module, "ExperimentWorker", WorkerStub)

    args = Namespace(
        worker_id="idle-sigterm-worker",
        lease_seconds=300,
        poll_interval=5,
        once=False,
    )

    assert cli._run_worker(args) == 0
    assert WorkerStub.calls == 1
    assert engine.disposed is True
    assert monitor_stub.instances[0].started is True
    assert monitor_stub.instances[0].stopped is True
    assert signal.getsignal(signal.SIGTERM) is original_handler
    assert "Worker stopped. Runs processed: 0" in capsys.readouterr().out
