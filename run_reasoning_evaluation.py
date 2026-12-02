import argparse

from src.bio_toolkit.reasoning_evaluator import (
    evaluate_reasoning_dataset_file,
    save_reasoning_report,
)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate scientific reasoning using a weighted rubric."
    )
    parser.add_argument(
        "--dataset",
        default="data/reasoning_evaluation_dataset.json",
        help="Path to the reasoning evaluation dataset.",
    )
    parser.add_argument(
        "--output",
        default="outputs/reasoning_evaluation_report.json",
        help="Path where the JSON report will be saved.",
    )

    args = parser.parse_args()

    report = evaluate_reasoning_dataset_file(args.dataset)
    output_path = save_reasoning_report(report, args.output)

    print("Scientific reasoning evaluation completed.")
    print(f"Cases evaluated: {report['case_count']}")
    print(f"Average quality score: {report['average_score_percentage']:.2f}%")
    print("\nIndividual results:")

    for case in report["cases"]:
        evaluation = case["evaluation"]
        print(
            f"{case['case_id']} - {case['title']}: "
            f"{evaluation['score_percentage']:.2f}% "
            f"({evaluation['quality_band']})"
        )

    print(f"\nJSON report saved to: {output_path}")


if __name__ == "__main__":
    main()
