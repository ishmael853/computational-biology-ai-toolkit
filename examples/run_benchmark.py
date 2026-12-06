"""Example: run a scientific benchmark using a local Ollama model."""

import logging
from pathlib import Path

from bio_toolkit import configure_logging, run_ollama_benchmark


def main() -> None:
    """Run the benchmark and display its evaluation summary."""

    configure_logging(level="INFO")

    output_path = Path("outputs/examples/ollama_benchmark_report.json")

    report = run_ollama_benchmark(
        model_name="qwen2.5:1.5b",
        output_path=output_path,
        timeout=120,
    )

    summary = report["summary"]

    logging.getLogger(__name__).info(
        "Benchmark completed: %s/%s tests passed (%.2f%%).",
        summary["passed"],
        summary["total_tests"],
        summary["score_percentage"],
    )

    print(f"Report saved to: {output_path}")
    print(f"Passed: {summary['passed']}")
    print(f"Failed: {summary['failed']}")
    print(f"Score: {summary['score_percentage']}%")


if __name__ == "__main__":
    main()
