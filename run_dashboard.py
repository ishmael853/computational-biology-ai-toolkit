from pathlib import Path

from src.bio_toolkit.dashboard import generate_dashboard


def main():
    project_root = Path(__file__).resolve().parent

    report_path = (
        project_root
        / "outputs"
        / "integrated_evaluation_report.json"
    )

    output_dir = project_root / "outputs"

    result = generate_dashboard(report_path, output_dir)

    metrics = result["summary"]["metrics"]

    print("\nAI Evaluation Dashboard generated successfully.")
    print(f"Code candidates: {metrics['code_candidate_count']}")
    print(f"Reasoning cases: {metrics['reasoning_case_count']}")
    print(
        "Mean code accuracy: "
        f"{metrics['mean_code_accuracy_percentage']:.2f}%"
    )
    print(
        "Mean reasoning score: "
        f"{metrics['mean_reasoning_score_percentage']:.2f}%"
    )
    print(
        "Reasoning error occurrences: "
        f"{metrics['total_error_occurrences']}"
    )
    print(f"\nDashboard image: {result['dashboard_image']}")
    print(f"Dashboard JSON: {result['dashboard_report']}")


if __name__ == "__main__":
    main()
