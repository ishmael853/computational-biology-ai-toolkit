import json
from pathlib import Path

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
    assert args.provider == "ollama"
    assert args.model
    assert args.dataset is None
    assert args.output is None
    assert args.timeout > 0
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
