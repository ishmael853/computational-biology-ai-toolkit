import argparse

from src.bio_toolkit.integrated_evaluator import (
    integrate_evaluation_reports,
)


def main():
    parser = argparse.ArgumentParser(
        description="Run integrated scientific AI evaluation."
    )

    parser.add_argument(
        "--code-report",
        default="outputs/evaluation_report.json",
    )

    parser.add_argument(
        "--reasoning-report",
        default="outputs/reasoning_evaluation_report.json",
    )

    parser.add_argument(
        "--output",
        default="outputs/integrated_evaluation_report.json",
    )

    args = parser.parse_args()

    report = integrate_evaluation_reports(
        code_report_path=args.code_report,
        reasoning_report_path=args.reasoning_report,
        output_path=args.output,
    )

    print("\nINTEGRATED SCIENTIFIC AI EVALUATION")
    print("-" * 55)

    print("\nCODE BENCHMARK")
    for candidate in report["leaderboards"]["code_correctness"]:
        print(
            f'{candidate["rank"]}. {candidate["candidate"]}: '
            f'{candidate["score_percentage"]:.2f}%'
        )

    print("\nSCIENTIFIC REASONING")
    for case in report["reasoning_assessments"]:
        print(
            f'{case["case_id"]} - {case["title"]}: '
            f'{case["reasoning_score_percentage"]:.2f}% '
            f'({case["quality_band"]})'
        )

    print("\nINTEGRATION SUMMARY")
    summary = report["summary"]

    print("Code candidates:", summary["code_candidate_count"])
    print("Reasoning cases:", summary["reasoning_case_count"])
    print(
        "Candidates with combined scores:",
        summary["candidates_with_combined_scores"],
    )
    print(
        "Candidates awaiting reasoning assessments:",
        summary["candidates_without_linked_reasoning"],
    )

    print("\nERROR CLASSIFICATION")
    for category, count in report["error_analysis"][
        "error_category_counts"
    ].items():
        print(f"{category}: {count}")

    print(f"\nIntegrated report saved to: {args.output}")


if __name__ == "__main__":
    main()
