"""Example: evaluate an external model submission and process its report."""

from pathlib import Path

from bio_toolkit.external_benchmark_runner import run_external_benchmark


def main() -> None:
    """Evaluate an external model's responses and display the results."""

    project_root = Path(__file__).resolve().parents[1]

    submission_path = project_root / "examples" / "external_model_submission.json"
    output_path = project_root / "outputs" / "examples" / "external_model_report.json"

    report = run_external_benchmark(
        submission_path=submission_path,
        output_path=output_path,
    )

    summary = report["summary"]

    print("\nExternal Model Evaluation")
    print("-------------------------")
    print(f"Model: {report['evaluation_metadata']['model_name']}")
    print(f"Provider: {report['evaluation_metadata']['provider']}")
    print(f"Total tests: {summary['total_tests']}")
    print(f"Passed: {summary['passed']}")
    print(f"Failed: {summary['failed']}")
    print(f"Score: {summary['score_percentage']}%")
    print(f"Missing responses: {summary['missing_responses']}")

    print(f"\nFull evaluation report saved to: {output_path}")


if __name__ == "__main__":
    main()
