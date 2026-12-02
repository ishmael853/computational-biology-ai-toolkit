import json
from pathlib import Path

from src.bio_toolkit.ai_candidate import calculate_gc_content
from src.bio_toolkit.evaluation import evaluate_candidate


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

report = evaluate_candidate(
    calculate_gc_content,
    candidate_name="Simulated AI-generated GC calculator",
)

report_path = OUTPUT_DIR / "evaluation_report.json"

with report_path.open("w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

print("AI scientific code evaluation completed.")
print(f"Candidate: {report['evaluation_metadata']['candidate']}")
print(f"Tests passed: {report['summary']['passed']}")
print(f"Tests failed: {report['summary']['failed']}")
print(f"Correctness score: {report['summary']['score_percentage']}%")
print(f"Report saved to: {report_path}")

print("\nIndividual test results:")

for result in report["test_results"]:
    status = "PASS" if result["passed"] else "FAIL"
    print(f"{status}: {result['test_name']}")

    if result["error"]:
        print(f"    Reason: {result['error']}")
