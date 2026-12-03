import runpy
import sys
from pathlib import Path

import pytest

import run_external_benchmark


@pytest.fixture
def mock_report():
    return {
        "evaluation_metadata": {
            "provider": "Example Provider",
            "model_name": "Example Scientific Model",
            "model_version": "1.0",
            "dataset_name": "DNA GC Content Scientific Evaluation Dataset",
            "dataset_version": "3.0",
        },
        "summary": {
            "total_tests": 15,
            "passed": 15,
            "failed": 0,
            "score_percentage": 100.0,
            "missing_responses": 0,
        },
    }


def test_cli_runs_with_default_arguments(monkeypatch, mock_report):
    captured = {}

    def fake_runner(submission_path, output_path):
        captured["submission"] = submission_path
        captured["output"] = output_path
        return mock_report

    monkeypatch.setattr(
        run_external_benchmark,
        "run_external_benchmark",
        fake_runner,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_external_benchmark.py"],
    )

    result = run_external_benchmark.main()

    assert result == 0
    assert captured["submission"] == (run_external_benchmark.DEFAULT_SUBMISSION)
    assert captured["output"] == run_external_benchmark.DEFAULT_OUTPUT


def test_cli_accepts_custom_paths(monkeypatch, mock_report, tmp_path):
    submission = tmp_path / "submission.json"
    output = tmp_path / "report.json"

    def fake_runner(submission_path, output_path):
        assert submission_path == submission
        assert output_path == output
        return mock_report

    monkeypatch.setattr(
        run_external_benchmark,
        "run_external_benchmark",
        fake_runner,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_external_benchmark.py",
            "--submission",
            str(submission),
            "--output",
            str(output),
        ],
    )

    assert run_external_benchmark.main() == 0


def test_cli_displays_evaluation_summary(
    monkeypatch,
    mock_report,
    capsys,
):
    monkeypatch.setattr(
        run_external_benchmark,
        "run_external_benchmark",
        lambda submission_path, output_path: mock_report,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_external_benchmark.py"],
    )

    run_external_benchmark.main()

    captured = capsys.readouterr()

    assert "Example Provider" in captured.out
    assert "Example Scientific Model" in captured.out
    assert "Total tests: 15" in captured.out
    assert "Passed: 15" in captured.out
    assert "Accuracy: 100.0%" in captured.out


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("Submission not found"),
        TypeError("Invalid argument"),
        ValueError("Invalid submission"),
    ],
)
def test_cli_handles_evaluation_errors(
    monkeypatch,
    error,
    capsys,
):
    def failing_runner(submission_path, output_path):
        raise error

    monkeypatch.setattr(
        run_external_benchmark,
        "run_external_benchmark",
        failing_runner,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_external_benchmark.py"],
    )

    with pytest.raises(SystemExit) as exc_info:
        run_external_benchmark.main()

    assert exc_info.value.code == 1
    assert "Benchmark evaluation failed" in capsys.readouterr().err


def test_cli_entry_point_executes(monkeypatch, tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    script_path = project_root / "run_external_benchmark.py"
    submission = project_root / "examples" / "external_model_submission.json"
    output = tmp_path / "report.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script_path),
            "--submission",
            str(submission),
            "--output",
            str(output),
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_path(
            str(script_path),
            run_name="__main__",
        )

    assert exc_info.value.code == 0
    assert output.exists()
