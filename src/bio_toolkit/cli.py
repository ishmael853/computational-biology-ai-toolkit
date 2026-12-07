import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from bio_toolkit.ai_benchmark_repeatability import (
    analyze_ai_benchmark_repeatability,
)
from bio_toolkit.ai_benchmark_runner import (
    DEFAULT_PROMPT_VERSION,
    run_ai_benchmark,
)
from bio_toolkit.config import SUPPORTED_AI_PROVIDERS, settings
from bio_toolkit.logging_config import configure_logging
from bio_toolkit.provider_factory import (
    check_provider_readiness,
    create_provider,
)

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""

    parser = argparse.ArgumentParser(
        prog="bio-benchmark",
        description=(
            "Run scientific AI benchmarks and analyze benchmark repeatability."
        ),
    )

    parser.add_argument(
        "--provider",
        choices=sorted(SUPPORTED_AI_PROVIDERS),
        default=settings.ai_provider,
        help="AI provider to use (default: configured provider).",
    )

    parser.add_argument(
        "--model",
        default=settings.ollama_model,
        help="AI model name (default: configured Ollama model).",
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional path to a custom benchmark dataset.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path for saving the JSON benchmark report.",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=settings.ollama_timeout,
        help="Request timeout in seconds (default: configured timeout).",
    )

    parser.add_argument(
        "--prompt-version",
        default=DEFAULT_PROMPT_VERSION,
        help="Benchmark prompt version.",
    )

    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default=settings.log_level,
        help="Application logging level.",
    )

    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser(
        "health",
        help="Check AI provider service and model readiness.",
        description=(
            "Check whether the configured AI provider is reachable "
            "and the requested model is available."
        ),
    )

    repeatability_parser = subparsers.add_parser(
        "repeatability",
        help="Analyze repeatability across multiple benchmark reports.",
        description=(
            "Compare repeated benchmark runs for the same model, "
            "dataset, and prompt version."
        ),
    )

    repeatability_parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="Paths to the individual JSON benchmark reports.",
    )

    repeatability_parser.add_argument(
        "--output",
        dest="repeatability_output",
        type=Path,
        required=True,
        help="Path for saving the JSON repeatability report.",
    )

    return parser


def _run_health_check(args: argparse.Namespace) -> int:
    """Check provider readiness and print a structured JSON result."""

    readiness = check_provider_readiness(
        model_name=args.model,
        timeout=args.timeout,
    )

    print(
        json.dumps(
            asdict(readiness),
            indent=4,
            ensure_ascii=False,
        )
    )

    return 0 if readiness.status == "ready" else 1


def _run_repeatability_analysis(args: argparse.Namespace) -> int:
    """Load benchmark reports and save their repeatability analysis."""

    reports: list[dict[str, Any]] = []

    for input_path in args.input:
        report_data = json.loads(input_path.read_text(encoding="utf-8"))

        if not isinstance(report_data, dict):
            raise ValueError(
                f"Benchmark report must contain a JSON object: {input_path}"
            )

        reports.append(report_data)

    repeatability_report = analyze_ai_benchmark_repeatability(reports)

    output_path = args.repeatability_output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(repeatability_report, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    accuracy = repeatability_report["accuracy"]
    model = repeatability_report["model"]

    print("\nAI benchmark repeatability analysis completed.")
    print("----------------------------------------------")
    print(f"Provider:          {model['provider']}")
    print(f"Model:             {model['model_name']}")
    print(f"Runs analyzed:     {repeatability_report['run_count']}")
    print(f"Mean accuracy:     {accuracy['mean']}%")
    print(f"Median accuracy:   {accuracy['median']}%")
    print(f"Minimum accuracy:  {accuracy['minimum']}%")
    print(f"Maximum accuracy:  {accuracy['maximum']}%")
    print(f"Accuracy range:    {accuracy['range']}")
    print(f"Report saved to:   {output_path}")

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run a benchmark, health check, or repeatability analysis."""

    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        configure_logging(level=args.log_level)

        if args.command == "health":
            return _run_health_check(args)

        if args.command == "repeatability":
            return _run_repeatability_analysis(args)

        provider = create_provider(args.provider)

        report = run_ai_benchmark(
            provider=provider,
            model_name=args.model,
            dataset_path=args.dataset,
            output_path=args.output,
            timeout=args.timeout,
            prompt_version=args.prompt_version,
        )

    except OSError, TypeError, ValueError, NotImplementedError:
        logger.exception("AI benchmark operation failed.")
        return 1

    metadata = report["evaluation_metadata"]
    summary = report["summary"]
    execution = report["execution"]

    print("\nAI benchmark completed successfully.")
    print("-------------------------------------")
    print(f"Provider:          {execution['provider']}")
    print(f"Model:             {execution['model_name']}")
    print(f"Prompt version:    {execution['prompt_version']}")
    print(f"Total test cases:  {summary['total_tests']}")
    print(f"Passed:            {summary['passed']}")
    print(f"Failed:            {summary['failed']}")
    print(f"Score:             {summary['score_percentage']}%")
    print(f"Missing responses: {summary['missing_responses']}")
    print(f"Evaluated at:      {metadata['evaluated_at_utc']}")

    if args.output is not None:
        print(f"Report saved to:   {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
