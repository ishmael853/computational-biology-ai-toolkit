import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from bio_toolkit.ai_benchmark_runner import (
    DEFAULT_PROMPT_VERSION,
    run_ai_benchmark,
)
from bio_toolkit.config import SUPPORTED_AI_PROVIDERS, settings
from bio_toolkit.logging_config import configure_logging
from bio_toolkit.provider_factory import create_provider

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""

    parser = argparse.ArgumentParser(
        prog="bio-benchmark",
        description=(
            "Run the computational biology AI scientific evaluation benchmark."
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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the provider-independent AI benchmark from the command line."""

    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        configure_logging(level=args.log_level)

        provider = create_provider(args.provider)

        report = run_ai_benchmark(
            provider=provider,
            model_name=args.model,
            dataset_path=args.dataset,
            output_path=args.output,
            timeout=args.timeout,
            prompt_version=args.prompt_version,
        )

    except OSError, TypeError, ValueError:
        logger.exception("AI benchmark execution failed.")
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
