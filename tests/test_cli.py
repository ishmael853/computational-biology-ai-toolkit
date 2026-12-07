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


def test_build_parser_defaults() -> None:
    args = cli.build_parser().parse_args([])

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

    assert args.provider == "ollama"
    assert args.model == "test-model"
    assert args.dataset == Path("custom_dataset.json")
    assert args.output == Path("reports/result.json")
    assert args.timeout == 60
    assert args.prompt_version == "test-v1"
    assert args.log_level == "DEBUG"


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
