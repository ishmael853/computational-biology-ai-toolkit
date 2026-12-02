import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


def validate_benchmark_report(report):
    """Validate the combined evaluation report."""

    if not isinstance(report, dict):
        raise ValueError("Benchmark report must be a dictionary.")

    candidates = report.get("candidate_reports")

    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Benchmark report contains no candidate reports.")

    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("Each candidate report must be a dictionary.")

        required = {
            "evaluation_metadata",
            "summary",
            "category_scores",
            "difficulty_scores",
            "reliability_metrics",
        }

        missing = required - set(candidate)

        if missing:
            raise ValueError(
                f"Candidate report is missing: {', '.join(sorted(missing))}"
            )

        score = candidate["summary"].get("score_percentage")

        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not 0 <= score <= 100
        ):
            raise ValueError("Candidate accuracy must be between 0 and 100.")

    return True


def build_benchmark_analytics(report):
    """Build comparative benchmark analytics from candidate reports."""

    validate_benchmark_report(report)

    candidate_summaries = []
    difficulty_performance = {}
    category_performance = {}

    for candidate in report["candidate_reports"]:
        name = candidate["evaluation_metadata"]["candidate"]
        summary = candidate["summary"]

        candidate_summaries.append({
            "candidate": name,
            "total_tests": summary["total_tests"],
            "passed": summary["passed"],
            "failed": summary["failed"],
            "accuracy_percentage": summary["score_percentage"],
            "reliability_metrics": candidate["reliability_metrics"],
        })

        difficulty_performance[name] = candidate["difficulty_scores"]
        category_performance[name] = candidate["category_scores"]

    return {
        "analytics_version": "1.0",
        "source_suite": report.get("evaluation_suite", "Unknown"),
        "source_suite_version": report.get("suite_version", "Unknown"),
        "candidate_count": len(candidate_summaries),
        "dataset_version": (
            report["candidate_reports"][0]["evaluation_metadata"].get(
                "dataset_version", "Unknown"
            )
        ),
        "candidate_comparison": candidate_summaries,
        "difficulty_performance": difficulty_performance,
        "category_performance": category_performance,
    }


def plot_candidate_accuracy(analytics, output_path):
    """Compare overall candidate accuracy."""

    candidates = analytics["candidate_comparison"]
    names = [item["candidate"] for item in candidates]
    scores = [item["accuracy_percentage"] for item in candidates]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(names, scores)

    ax.set_title("Scientific Code Candidate Accuracy")
    ax.set_xlabel("Candidate implementation")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.tick_params(axis="x", labelrotation=20)

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{score:.1f}%",
            ha="center",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    return output_path


def plot_difficulty_performance(analytics, output_path):
    """Compare candidate performance at each difficulty level."""

    candidates = analytics["difficulty_performance"]

    levels = ["beginner", "intermediate", "advanced"]
    names = list(candidates)

    width = 0.8 / len(names)
    positions = list(range(len(levels)))

    fig, ax = plt.subplots(figsize=(10, 6))

    for index, name in enumerate(names):
        scores = [
            candidates[name].get(level, {}).get("score_percentage", 0)
            for level in levels
        ]

        offsets = [
            position - 0.4 + width / 2 + index * width
            for position in positions
        ]

        ax.bar(offsets, scores, width=width, label=name)

    ax.set_title("Candidate Performance by Difficulty")
    ax.set_xlabel("Difficulty level")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(positions)
    ax.set_xticklabels(levels)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    return output_path


def plot_category_performance(analytics, output_path):
    """Compare candidate performance across scientific test categories."""

    candidates = analytics["category_performance"]

    categories = sorted({
        category
        for scores in candidates.values()
        for category in scores
    })

    names = list(candidates)
    width = 0.8 / len(names)
    positions = list(range(len(categories)))

    fig, ax = plt.subplots(figsize=(12, 6))

    for index, name in enumerate(names):
        scores = [
            candidates[name].get(category, {}).get("score_percentage", 0)
            for category in categories
        ]

        offsets = [
            position - 0.4 + width / 2 + index * width
            for position in positions
        ]

        ax.bar(offsets, scores, width=width, label=name)

    ax.set_title("Candidate Performance by Test Category")
    ax.set_xlabel("Scientific test category")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(positions)
    ax.set_xticklabels(categories, rotation=25, ha="right")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    return output_path


def generate_benchmark_analytics(report_path, output_dir):
    """Generate analytics JSON and comparative benchmark charts."""

    report_path = Path(report_path)
    output_dir = Path(output_dir)

    if not report_path.exists():
        raise FileNotFoundError(
            f"Benchmark report not found: {report_path}"
        )

    with report_path.open("r", encoding="utf-8-sig") as file:
        report = json.load(file)

    analytics = build_benchmark_analytics(report)
    output_dir.mkdir(parents=True, exist_ok=True)

    analytics_path = output_dir / "benchmark_analytics.json"

    with analytics_path.open("w", encoding="utf-8") as file:
        json.dump(analytics, file, indent=4, allow_nan=False)

    plot_candidate_accuracy(
        analytics,
        output_dir / "candidate_accuracy.png",
    )

    plot_difficulty_performance(
        analytics,
        output_dir / "difficulty_performance.png",
    )

    plot_category_performance(
        analytics,
        output_dir / "category_performance.png",
    )

    return analytics
