import json

import pytest

from src.bio_toolkit.ai_candidate import calculate_gc_content
from src.bio_toolkit.ai_candidate_iupac import calculate_gc_content_iupac
from src.bio_toolkit.reference import calculate_gc_content_reference
from src.bio_toolkit.evaluation import evaluate_candidate
from src.bio_toolkit.benchmark_analytics import (
    build_benchmark_analytics,
    generate_benchmark_analytics,
    validate_benchmark_report,
)


@pytest.fixture
def benchmark_report():
    candidates = [
        ("Trusted reference", calculate_gc_content_reference),
        ("Flawed candidate", calculate_gc_content),
        ("IUPAC candidate", calculate_gc_content_iupac),
    ]

    return {
        "evaluation_suite": "Computational Biology AI Code Benchmark",
        "suite_version": "3.0",
        "candidate_count": len(candidates),
        "candidate_reports": [
            evaluate_candidate(function, name)
            for name, function in candidates
        ],
    }


def test_validate_benchmark_report(benchmark_report):
    assert validate_benchmark_report(benchmark_report) is True


def test_rejects_empty_candidate_reports():
    with pytest.raises(ValueError):
        validate_benchmark_report({"candidate_reports": []})


def test_builds_candidate_comparison(benchmark_report):
    analytics = build_benchmark_analytics(benchmark_report)

    assert analytics["candidate_count"] == 3
    assert len(analytics["candidate_comparison"]) == 3


def test_reference_and_iupac_candidates_have_full_accuracy(
    benchmark_report,
):
    analytics = build_benchmark_analytics(benchmark_report)

    scores = {
        item["candidate"]: item["accuracy_percentage"]
        for item in analytics["candidate_comparison"]
    }

    assert scores["Trusted reference"] == 100.0
    assert scores["IUPAC candidate"] == 100.0
    assert scores["Flawed candidate"] < 100.0


def test_difficulty_performance_is_included(benchmark_report):
    analytics = build_benchmark_analytics(benchmark_report)

    for candidate_scores in analytics["difficulty_performance"].values():
        assert set(candidate_scores) == {
            "beginner",
            "intermediate",
            "advanced",
        }


def test_category_performance_is_included(benchmark_report):
    analytics = build_benchmark_analytics(benchmark_report)

    categories = analytics["category_performance"][
        "Trusted reference"
    ]

    assert "typical_input" in categories
    assert "ambiguity_support" in categories
    assert "input_validation" in categories
    assert "edge_cases" in categories


def test_generates_analytics_files(benchmark_report, tmp_path):
    report_path = tmp_path / "evaluation_report.json"
    output_dir = tmp_path / "outputs"

    report_path.write_text(
        json.dumps(benchmark_report),
        encoding="utf-8",
    )

    analytics = generate_benchmark_analytics(
        report_path,
        output_dir,
    )

    assert analytics["candidate_count"] == 3

    expected_files = [
        "benchmark_analytics.json",
        "candidate_accuracy.png",
        "difficulty_performance.png",
        "category_performance.png",
    ]

    for filename in expected_files:
        file_path = output_dir / filename
        assert file_path.exists()
        assert file_path.stat().st_size > 0


def test_missing_report_file_raises_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        generate_benchmark_analytics(
            tmp_path / "missing.json",
            tmp_path / "outputs",
        )
