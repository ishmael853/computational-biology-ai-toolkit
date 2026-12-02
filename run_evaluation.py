import json
from pathlib import Path

from src.bio_toolkit.reference import calculate_gc_content_reference
from src.bio_toolkit.ai_candidate import calculate_gc_content
from src.bio_toolkit.ai_candidate_iupac import calculate_gc_content_iupac
from src.bio_toolkit.evaluation import evaluate_candidate


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

CANDIDATES = [
    (
        "Trusted reference implementation",
        calculate_gc_content_reference,
    ),
    (
        "Simulated flawed AI candidate",
        calculate_gc_content,
    ),
    (
        "Simulated IUPAC-capable candidate",
        calculate_gc_content_iupac,
    ),
]

reports = []

print("Starting comparative scientific code evaluation...\n")

for candidate_name, candidate_function in CANDIDATES:
    report = evaluate_candidate(
        candidate_function,
        candidate_name=candidate_name,
    )

    reports.append(report)

    summary = report["summary"]

    print(f"Candidate: {candidate_name}")
    print(f"Tests passed: {summary['passed']}/{summary['total_tests']}")
    print(f"Tests failed: {summary['failed']}")
    print(f"Correctness score: {summary['score_percentage']}%")
    print("-" * 50)

combined_report = {
    "evaluation_suite": "Computational Biology AI Code Benchmark",
    "suite_version": "2.0",
    "candidate_count": len(reports),
    "candidate_reports": reports,
}

report_path = OUTPUT_DIR / "evaluation_report.json"

with report_path.open("w", encoding="utf-8") as file:
    json.dump(combined_report, file, indent=4, allow_nan=False)

print("\nComparative evaluation completed.")
print(f"Report saved to: {report_path}")
