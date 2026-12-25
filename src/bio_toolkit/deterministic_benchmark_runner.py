import json
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

from bio_toolkit.benchmark_dataset import load_evaluation_dataset
from bio_toolkit.external_model_evaluator import evaluate_model_responses
from bio_toolkit.sequence_analyzer import analyze_sequence


def run_deterministic_gc_benchmark(
    dataset_path: Path | None = None,
    output_path: Path | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Evaluate the deterministic sequence analyzer against the GC benchmark."""

    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback must be callable or None.")

    benchmark_started = perf_counter()
    dataset_data = load_evaluation_dataset(dataset_path)
    cases = dataset_data["test_cases"]

    responses = []

    for completed_cases, case in enumerate(cases):
        if progress_callback is not None:
            progress_callback(completed_cases, len(cases))

        try:
            result = analyze_sequence(case["id"], case["sequence"])
            response = {"case_id": case["id"], "answer": result["GC_content"]}
        except ValueError as exc:
            response = {"case_id": case["id"], "error_type": type(exc).__name__}

        responses.append(response)

    if progress_callback is not None:
        progress_callback(len(cases), len(cases))

    report = evaluate_model_responses(
        model_metadata={
            "provider": "Python",
            "model_name": "bio_toolkit.sequence_analyzer.analyze_sequence",
            "prompt_version": "deterministic-v1",
        },
        responses=responses,
        dataset_path=dataset_path,
    )

    duration_seconds = round(perf_counter() - benchmark_started, 6)

    report["evaluation_metadata"]["evaluation_type"] = (
        "Deterministic scientific reference evaluation"
    )
    report["evaluation_notice"] = (
        "This report evaluates the deterministic sequence analyzer. "
        "It does not evaluate an AI model or model-generated source code."
    )
    report["execution"] = {
        "implementation": "bio_toolkit.sequence_analyzer.analyze_sequence",
        "duration_seconds": duration_seconds,
        "cases_submitted": len(responses),
        "dataset_cases": len(cases),
    }

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, indent=4, ensure_ascii=False),
            encoding="utf-8",
        )

    return report
