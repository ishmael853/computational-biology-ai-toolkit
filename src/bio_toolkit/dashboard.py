import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


def validate_integrated_report(report):
    """Validate the integrated evaluation report used by the dashboard."""

    if not isinstance(report, dict):
        raise ValueError("Integrated report must be a dictionary.")

    required = {
        "summary",
        "candidate_results",
        "reasoning_assessments",
        "error_analysis",
        "evaluation_notice",
    }

    missing = required - set(report)

    if missing:
        raise ValueError(
            f"Integrated report is missing: {', '.join(sorted(missing))}"
        )

    if not isinstance(report["candidate_results"], list):
        raise ValueError("Candidate results must be a list.")

    if not isinstance(report["reasoning_assessments"], list):
        raise ValueError("Reasoning assessments must be a list.")

    if not isinstance(report["error_analysis"], dict):
        raise ValueError("Error analysis must be a dictionary.")

    for candidate in report["candidate_results"]:
        score = candidate.get("code_score_percentage")

        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not 0 <= score <= 100
        ):
            raise ValueError("Candidate code scores must be between 0 and 100.")

    for assessment in report["reasoning_assessments"]:
        score = assessment.get("reasoning_score_percentage")

        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not 0 <= score <= 100
        ):
            raise ValueError(
                "Reasoning assessment scores must be between 0 and 100."
            )

    error_counts = report["error_analysis"].get("error_category_counts")

    if not isinstance(error_counts, dict):
        raise ValueError("Error category counts must be a dictionary.")

    for category, count in error_counts.items():
        if (
            not isinstance(category, str)
            or not isinstance(count, int)
            or isinstance(count, bool)
            or count < 0
        ):
            raise ValueError("Error categories must have non-negative integer counts.")

    return True


def build_dashboard_summary(report):
    """Build a concise dashboard summary without inventing linked scores."""

    validate_integrated_report(report)

    summary = report["summary"]
    candidates = report["candidate_results"]
    assessments = report["reasoning_assessments"]
    error_analysis = report["error_analysis"]

    code_scores = [
        candidate["code_score_percentage"]
        for candidate in candidates
    ]

    reasoning_scores = [
        assessment["reasoning_score_percentage"]
        for assessment in assessments
    ]

    mean_code_score = (
        sum(code_scores) / len(code_scores)
        if code_scores else 0.0
    )

    mean_reasoning_score = (
        sum(reasoning_scores) / len(reasoning_scores)
        if reasoning_scores else 0.0
    )

    return {
        "dashboard_version": "1.0",
        "evaluation_suite": report.get(
            "evaluation_suite", "Unknown evaluation suite"
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": {
            "code_candidate_count": len(candidates),
            "reasoning_case_count": len(assessments),
            "mean_code_accuracy_percentage": round(mean_code_score, 2),
            "mean_reasoning_score_percentage": round(mean_reasoning_score, 2),
            "candidates_with_combined_scores": summary.get(
                "candidates_with_combined_scores", 0
            ),
            "candidates_without_linked_reasoning": summary.get(
                "candidates_without_linked_reasoning", len(candidates)
            ),
            "total_error_occurrences": error_analysis.get(
                "total_error_occurrences", 0
            ),
        },
        "candidate_performance": [
            {
                "candidate": candidate["candidate"],
                "code_score_percentage": candidate["code_score_percentage"],
                "passed": candidate["code_tests"]["passed"],
                "failed": candidate["code_tests"]["failed"],
            }
            for candidate in candidates
        ],
        "reasoning_performance": [
            {
                "case_id": assessment["case_id"],
                "title": assessment["title"],
                "score_percentage": assessment["reasoning_score_percentage"],
                "quality_band": assessment["quality_band"],
            }
            for assessment in assessments
        ],
        "error_category_counts": error_analysis["error_category_counts"],
        "evaluation_notice": report["evaluation_notice"],
    }


def plot_evaluation_dashboard(report, output_path):
    """Generate a four-panel visual dashboard from an integrated report."""

    validate_integrated_report(report)

    candidates = report["candidate_results"]
    assessments = report["reasoning_assessments"]
    error_counts = report["error_analysis"]["error_category_counts"]
    summary = report["summary"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle(
        "Computational Biology AI Evaluation Dashboard",
        fontsize=17,
        fontweight="bold",
    )

    # Panel 1: Code candidate performance
    ax = axes[0, 0]
    candidate_names = [
        item["candidate"].replace(" ", "\n", 2)
        for item in candidates
    ]
    candidate_scores = [
        item["code_score_percentage"]
        for item in candidates
    ]

    bars = ax.bar(candidate_names, candidate_scores)
    ax.set_title("Code Benchmark Accuracy")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", alpha=0.25)

    for bar, score in zip(bars, candidate_scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{score:.1f}%",
            ha="center",
            fontsize=9,
        )

    # Panel 2: Scientific reasoning performance
    ax = axes[0, 1]
    reasoning_labels = [
        item["case_id"] for item in assessments
    ]
    reasoning_scores = [
        item["reasoning_score_percentage"]
        for item in assessments
    ]

    bars = ax.bar(reasoning_labels, reasoning_scores)
    ax.set_title("Scientific Reasoning Quality")
    ax.set_xlabel("Assessment case")
    ax.set_ylabel("Quality score (%)")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", alpha=0.25)

    for bar, score in zip(bars, reasoning_scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{score:.1f}%",
            ha="center",
            fontsize=9,
        )

    # Panel 3: Reasoning error distribution
    ax = axes[1, 0]
    categories = sorted(error_counts)
    counts = [error_counts[category] for category in categories]

    if categories:
        bars = ax.barh(categories, counts)
        ax.set_xlabel("Occurrences")
        ax.set_title("Scientific Reasoning Error Distribution")
        ax.grid(axis="x", alpha=0.25)

        for bar, count in zip(bars, counts):
            ax.text(
                bar.get_width() + 0.03,
                bar.get_y() + bar.get_height() / 2,
                str(count),
                va="center",
            )
    else:
        ax.text(
            0.5, 0.5, "No reasoning errors recorded",
            ha="center", va="center",
        )
        ax.set_title("Scientific Reasoning Error Distribution")
        ax.set_axis_off()

    # Panel 4: Evaluation coverage and summary
    ax = axes[1, 1]
    ax.set_title("Evaluation Coverage")
    ax.axis("off")

    coverage_text = (
        f"Code candidates evaluated: "
        f"{summary.get('code_candidate_count', len(candidates))}\n\n"
        f"Scientific reasoning cases: "
        f"{summary.get('reasoning_case_count', len(assessments))}\n\n"
        f"Candidates with linked reasoning: "
        f"{summary.get('candidates_with_combined_scores', 0)}\n\n"
        f"Candidates without linked reasoning: "
        f"{summary.get('candidates_without_linked_reasoning', len(candidates))}\n\n"
        f"Total reasoning error occurrences: "
        f"{report['error_analysis'].get('total_error_occurrences', 0)}"
    )

    ax.text(
        0.08,
        0.85,
        coverage_text,
        transform=ax.transAxes,
        fontsize=12,
        verticalalignment="top",
        linespacing=1.5,
    )

    fig.text(
        0.5,
        0.015,
        "Reasoning assessments are illustrative rubric evaluations. "
        "Candidate-level combined scores require explicit case mapping.",
        ha="center",
        fontsize=9,
        wrap=True,
    )

    fig.tight_layout(rect=[0, 0.045, 1, 0.95])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return output_path


def generate_dashboard(integrated_report_path, output_dir):
    """Generate the dashboard image and its JSON summary report."""

    integrated_report_path = Path(integrated_report_path)
    output_dir = Path(output_dir)

    if not integrated_report_path.exists():
        raise FileNotFoundError(
            f"Integrated evaluation report not found: {integrated_report_path}"
        )

    with integrated_report_path.open("r", encoding="utf-8-sig") as file:
        report = json.load(file)

    dashboard_summary = build_dashboard_summary(report)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_path = output_dir / "evaluation_dashboard.png"
    json_path = output_dir / "dashboard_report.json"

    plot_evaluation_dashboard(report, image_path)

    dashboard_summary["source_report"] = str(integrated_report_path)
    dashboard_summary["dashboard_image"] = str(image_path)

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(dashboard_summary, file, indent=4, allow_nan=False)

    return {
        "dashboard_image": image_path,
        "dashboard_report": json_path,
        "summary": dashboard_summary,
    }
