from pathlib import Path

from src.bio_toolkit.benchmark_analytics import generate_benchmark_analytics


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

REPORT_PATH = OUTPUT_DIR / "evaluation_report.json"

analytics = generate_benchmark_analytics(
    report_path=REPORT_PATH,
    output_dir=OUTPUT_DIR,
)

print("Benchmark analytics generated successfully.")
print(f"Candidates evaluated: {analytics['candidate_count']}")

for candidate in analytics["candidate_comparison"]:
    print(
        f"{candidate['candidate']}: "
        f"{candidate['accuracy_percentage']}% accuracy"
    )

print("\nGenerated files:")
print(OUTPUT_DIR / "benchmark_analytics.json")
print(OUTPUT_DIR / "candidate_accuracy.png")
print(OUTPUT_DIR / "difficulty_performance.png")
print(OUTPUT_DIR / "category_performance.png")
