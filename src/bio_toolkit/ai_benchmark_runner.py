import json
import logging
import math
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

from bio_toolkit.benchmark_dataset import load_evaluation_dataset
from bio_toolkit.external_model_evaluator import evaluate_model_responses
from bio_toolkit.provider_interface import (
    AIProvider,
    AIProviderError,
    GenerationRequest,
)

logger = logging.getLogger(__name__)

DEFAULT_PROMPT_VERSION = "gc-content-v2"
DEFAULT_BENCHMARK_TEMPERATURE = 0.0
DEFAULT_BENCHMARK_SEED = 42
MAX_RAW_RESPONSE_CHARS = 4096
SUPPORTED_PROMPT_VERSIONS = ("gc-content-v2", "gc-content-v3", "gc-content-v4")
SAFE_PROVIDER_ERROR_MESSAGE = "Provider request failed."
USAGE_METRICS = (
    "prompt_eval_count",
    "eval_count",
    "prompt_token_count",
    "candidates_token_count",
    "total_token_count",
    "cached_content_token_count",
    "thoughts_token_count",
    "tool_use_prompt_token_count",
)

GC_CONTRIBUTION_TABLE = """
A=0, T=0, G=1, C=1,
R=0.5, Y=0.5, K=0.5, M=0.5,
S=1, W=0, B=2/3, V=2/3,
D=1/3, H=1/3, N=0.5.
"""


GC_CONTRIBUTIONS = """
Use these GC contributions for each nucleotide:
A=0, T=0, G=1, C=1,
R=0.5, Y=0.5, K=0.5, M=0.5,
S=1, W=0, B=2/3, V=2/3,
D=1/3, H=1/3, N=0.5.

Calculate the mean contribution across all sequence characters,
then multiply by 100 and round to two decimal places.
Treat the sequence as case-insensitive.
Leading and trailing whitespace may be ignored.
An empty sequence or a sequence containing unsupported characters
must produce a ValueError classification.
Internal whitespace is unsupported.
"""


def build_gc_prompt(
    case: dict[str, Any],
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> str:
    """Build a versioned benchmark prompt without revealing expected results."""

    if prompt_version not in SUPPORTED_PROMPT_VERSIONS:
        raise ValueError(f"Unsupported prompt_version: {prompt_version}")

    sequence = case.get("sequence")

    if not isinstance(sequence, str):
        raise ValueError("Benchmark case sequence must be a string.")

    sequence_json = json.dumps(sequence)

    if prompt_version == "gc-content-v2":
        return f"""
You are completing a scientific DNA sequence analysis task.

Task:
Calculate the GC content percentage of the supplied DNA sequence.

Scientific rules:
{GC_CONTRIBUTIONS}

Sequence:
{sequence_json}

Instructions:
1. Convert the sequence to uppercase.
2. Ignore leading and trailing whitespace only.
3. Reject an empty sequence.
4. Reject any character not included in the supported IUPAC nucleotide symbols.
5. Look up the GC contribution of each nucleotide using the supplied table.
6. Calculate the mean contribution across all sequence characters.
7. Multiply the mean by 100 and round the result to two decimal places.
8. If the sequence is invalid, classify the error as ValueError.
9. Return exactly one JSON object.

Response format:
- For a valid sequence, return one key named "answer", containing a JSON number.
- For an invalid sequence, return one key named "error_type", containing "ValueError".
- Do not include explanations, Markdown, examples, or additional fields.
""".strip()

    if prompt_version == "gc-content-v4":
        normalized_sequence = sequence.strip().upper()
        position_lines = (
            "\n".join(
                f"{index}: {character if not character.isspace() else '[SPACE]'}"
                for index, character in enumerate(normalized_sequence, start=1)
            )
            or "(no characters)"
        )

        return f"""
Calculate the GC content percentage of this DNA sequence.

Scientific rules:
{GC_CONTRIBUTIONS}

Original sequence:
{sequence_json}

Numbered sequence positions:
{position_lines}

Instructions:
1. Examine every numbered position exactly once.
2. Determine the GC contribution of each nucleotide using the supplied table.
3. Reject an empty sequence.
4. Reject unsupported characters, including internal whitespace.
5. Add all contributions.
6. Divide the total contribution by the number of characters.
7. Multiply by 100 and round to two decimal places.
8. Classify invalid sequences as ValueError.
9. Return exactly one JSON object.

For valid sequences, return:
{{"answer": calculated_number}}

For invalid sequences, return:
{{"error_type": "ValueError"}}

Do not include explanations or Markdown.
""".strip()

    return f"""
Calculate the GC content percentage of this DNA sequence.

Nucleotide GC contributions:
{GC_CONTRIBUTION_TABLE}

Sequence:
{sequence_json}

For each character, use its corresponding contribution.
Add all contributions, divide by the number of characters,
and multiply by 100. Round to two decimal places.

Return exactly one JSON object:
{{"answer": calculated_number}}

Do not include explanations or Markdown.
""".strip()


def parse_model_answer(content: str) -> dict[str, Any]:
    """Parse and validate a model's structured benchmark response."""

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError, TypeError:
        return {"error_type": "InvalidModelResponse"}

    if not isinstance(parsed, dict):
        return {"error_type": "InvalidModelResponse"}

    if set(parsed) == {"answer"}:
        answer = parsed["answer"]

        if (
            isinstance(answer, bool)
            or not isinstance(answer, (int, float))
            or not math.isfinite(answer)
        ):
            return {"error_type": "InvalidModelResponse"}

        return {"answer": answer}

    if set(parsed) == {"error_type"}:
        error_type = parsed["error_type"]

        if not isinstance(error_type, str) or not error_type.strip():
            return {"error_type": "InvalidModelResponse"}

        return {"error_type": error_type}

    return {"error_type": "InvalidModelResponse"}


def run_ai_benchmark(
    provider: AIProvider,
    model_name: str,
    dataset_path: Path | None = None,
    output_path: Path | None = None,
    timeout: int = 120,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run the scientific benchmark using any compatible AI provider."""

    if not callable(getattr(provider, "generate", None)):
        raise TypeError("provider must implement the AIProvider interface.")

    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string.")

    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        raise ValueError("timeout must be a positive integer.")

    if (
        not isinstance(prompt_version, str)
        or prompt_version not in SUPPORTED_PROMPT_VERSIONS
    ):
        raise ValueError(
            f"Unsupported prompt_version. Supported versions: "
            f"{', '.join(SUPPORTED_PROMPT_VERSIONS)}."
        )

    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback must be callable or None.")

    logger.info(
        "Starting AI benchmark using provider '%s' and model '%s'.",
        type(provider).__name__,
        model_name,
    )

    benchmark_started = perf_counter()

    dataset_data = load_evaluation_dataset(dataset_path)
    dataset = dataset_data["test_cases"]

    logger.info("Loaded %s benchmark evaluation cases.", len(dataset))

    responses: list[dict[str, Any]] = []
    response_diagnostics: list[dict[str, Any]] = []
    provider_errors: list[dict[str, str]] = []
    observed_providers: set[str] = set()
    observed_models: set[str] = set()
    usage_totals: dict[str, int] = {}
    finish_reasons: dict[str, int] = {}
    successful_generations = 0

    for completed_cases, case in enumerate(dataset):
        if progress_callback is not None:
            progress_callback(completed_cases, len(dataset))

        case_id = case["id"]
        prompt = build_gc_prompt(case, prompt_version)

        try:
            generated = provider.generate(
                GenerationRequest(
                    prompt=prompt,
                    model_name=model_name,
                    timeout=timeout,
                    temperature=DEFAULT_BENCHMARK_TEMPERATURE,
                    seed=DEFAULT_BENCHMARK_SEED,
                )
            )

            successful_generations += 1
            raw_content = generated.content
            parsed_answer = parse_model_answer(raw_content)

            if "answer" in parsed_answer:
                parse_status = "parsed_answer"
            elif parsed_answer["error_type"] == "InvalidModelResponse":
                parse_status = "invalid_model_response"
            else:
                parse_status = "parsed_error"

            response_diagnostics.append(
                {
                    "case_id": case_id,
                    "parse_status": parse_status,
                    "raw_response": raw_content[:MAX_RAW_RESPONSE_CHARS],
                    "raw_response_length": len(raw_content),
                    "truncated": len(raw_content) > MAX_RAW_RESPONSE_CHARS,
                }
            )

            if generated.provider.strip():
                observed_providers.add(generated.provider.strip())

            if generated.model_name.strip():
                observed_models.add(generated.model_name.strip())

            if isinstance(generated.usage, dict):
                for metric in USAGE_METRICS:
                    value = generated.usage.get(metric)

                    if (
                        isinstance(value, int)
                        and not isinstance(value, bool)
                        and value >= 0
                    ):
                        usage_totals[metric] = usage_totals.get(metric, 0) + value

            finish_reason = generated.finish_reason

            if isinstance(finish_reason, str) and finish_reason.strip():
                normalized_reason = finish_reason.strip()[:64]
                finish_reasons[normalized_reason] = (
                    finish_reasons.get(normalized_reason, 0) + 1
                )

        except AIProviderError as exc:
            logger.warning(
                "Provider request failed for benchmark case '%s' (%s).",
                case_id,
                type(exc).__name__,
            )

            provider_errors.append(
                {
                    "case_id": case_id,
                    "error_type": type(exc).__name__,
                    "message": SAFE_PROVIDER_ERROR_MESSAGE,
                }
            )

            response_diagnostics.append(
                {
                    "case_id": case_id,
                    "parse_status": "provider_error",
                    "raw_response": None,
                    "raw_response_length": 0,
                    "truncated": False,
                }
            )

            parsed_answer = {"error_type": "ProviderError"}

        responses.append(
            {
                "case_id": case_id,
                **parsed_answer,
            }
        )

    if progress_callback is not None:
        progress_callback(len(dataset), len(dataset))

    model_metadata = {
        "provider": getattr(provider, "provider_name", type(provider).__name__),
        "model_name": model_name,
        "prompt_version": prompt_version,
        "temperature": DEFAULT_BENCHMARK_TEMPERATURE,
        "seed": DEFAULT_BENCHMARK_SEED,
    }

    report = evaluate_model_responses(
        model_metadata=model_metadata,
        responses=responses,
        dataset_path=dataset_path,
    )

    report["response_diagnostics"] = response_diagnostics

    duration_seconds = round(perf_counter() - benchmark_started, 6)

    logger.info(
        "AI benchmark evaluation completed: %s cases submitted in %.6f seconds.",
        len(responses),
        duration_seconds,
    )

    report["execution"] = {
        "provider": model_metadata["provider"],
        "model_name": model_name,
        "prompt_version": prompt_version,
        "temperature": DEFAULT_BENCHMARK_TEMPERATURE,
        "seed": DEFAULT_BENCHMARK_SEED,
        "timeout_seconds": timeout,
        "duration_seconds": duration_seconds,
        "cases_submitted": len(responses),
        "dataset_cases": len(dataset),
        "successful_generations": successful_generations,
        "observed_providers": sorted(observed_providers),
        "observed_models": sorted(observed_models),
        "usage_totals": usage_totals,
        "finish_reasons": finish_reasons,
        "provider_errors": provider_errors,
    }

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        output.write_text(
            json.dumps(report, indent=4, ensure_ascii=False),
            encoding="utf-8",
        )

        logger.info("Benchmark report saved successfully.")

    return report
