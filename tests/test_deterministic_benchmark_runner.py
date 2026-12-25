import json

import pytest

from bio_toolkit.deterministic_benchmark_runner import (
    run_deterministic_gc_benchmark,
)


def test_deterministic_benchmark_scores_all_cases():
    report = run_deterministic_gc_benchmark()

    assert report["summary"] == {
        "total_tests": 15,
        "passed": 15,
        "failed": 0,
        "score_percentage": 100.0,
        "missing_responses": 0,
    }
    assert report["evaluation_metadata"]["evaluation_type"] == (
        "Deterministic scientific reference evaluation"
    )
    assert report["execution"]["cases_submitted"] == 15


def test_deterministic_benchmark_reports_reference_implementation():
    report = run_deterministic_gc_benchmark()

    assert report["execution"]["implementation"] == (
        "bio_toolkit.sequence_analyzer.analyze_sequence"
    )
    assert "does not evaluate an AI model" in report["evaluation_notice"]


def test_deterministic_benchmark_saves_json_report(tmp_path):
    output_path = tmp_path / "reports" / "deterministic.json"

    report = run_deterministic_gc_benchmark(output_path=output_path)

    saved_report = json.loads(output_path.read_text(encoding="utf-8"))

    assert saved_report == report
    assert saved_report["summary"]["score_percentage"] == 100.0


def test_deterministic_benchmark_reports_progress():
    progress = []

    run_deterministic_gc_benchmark(
        progress_callback=lambda completed, total: progress.append((completed, total))
    )

    assert len(progress) == 16
    assert progress[0] == (0, 15)
    assert progress[-1] == (15, 15)


def test_deterministic_benchmark_rejects_invalid_progress_callback():
    with pytest.raises(TypeError, match="progress_callback must be callable"):
        run_deterministic_gc_benchmark(progress_callback="invalid")
