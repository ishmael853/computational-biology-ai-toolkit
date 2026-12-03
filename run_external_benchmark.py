import argparse
from pathlib import Path

from src.bio_toolkit.external_benchmark_runner import (
    PROJECT_ROOT,
    run_external_benchmark,
)

DEFAULT_SUBMISSION = PROJECT_ROOT / "examples" / "external_model_submission.json"

DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "external_model_evaluation_report.json"


def main() -> int:
    """Run an external AI model benchmark from the command line."""

    parser = argparse.ArgumentParser(
        description=("Evaluate structured responses from an external AI model.")
    )

    parser.add_argument(
        "--submission",
        type=Path,
        default=DEFAULT_SUBMISSION,
        help="Path to the model submission JSON file.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path where the evaluation report will be saved.",
    )

    args = parser.parse_args()

    try:
        report = run_external_benchmark(
            submission_path=args.submission,
            output_path=args.output,
        )
    except (OSError, TypeError, ValueError) as exc:
        parser.exit(
            status=1,
            message=f"Benchmark evaluation failed: {exc}\n",
        )

    metadata = report["evaluation_metadata"]
    summary = report["summary"]

    print("\nExternal AI Model Benchmark")
    print("=" * 45)
    print(f"Provider: {metadata['provider']}")
    print(f"Model: {metadata['model_name']}")
    print(f"Model version: {metadata['model_version']}")
    print(f"Dataset: {metadata['dataset_name']}")
    print(f"Dataset version: {metadata['dataset_version']}")
    print("-" * 45)
    print(f"Total tests: {summary['total_tests']}")
    print(f"Passed: {summary['passed']}")
    print(f"Failed: {summary['failed']}")
    print(f"Accuracy: {summary['score_percentage']}%")
    print(f"Missing responses: {summary['missing_responses']}")
    print("-" * 45)
    print(f"Report saved to: {args.output.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
