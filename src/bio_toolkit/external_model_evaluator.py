import math
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.bio_toolkit.benchmark_dataset import (
    DATASET_PATH,
    load_evaluation_dataset,
)
from src.bio_toolkit.evaluation import calculate_group_scores

REQUIRED_MODEL_FIELDS = {
    "provider",
    "model_name",
    "prompt_version",
}


def _validate_model_metadata(model_metadata: dict[str, Any]) -> None:
    """Validate identifying metadata for an external AI model."""

    if not isinstance(model_metadata, dict):
        raise TypeError("model_metadata must be a dictionary.")

    missing = REQUIRED_MODEL_FIELDS - set(model_metadata)

    if missing:
        raise ValueError(f"Model metadata is missing fields: {sorted(missing)}")

    for field in REQUIRED_MODEL_FIELDS:
        value = model_metadata[field]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string.")

    model_version = model_metadata.get("model_version")

    if model_version is not None and (
        not isinstance(model_version, str) or not model_version.strip()
    ):
        raise ValueError("model_version must be a non-empty string.")


def _validate_responses(
    responses: list[dict[str, Any]],
    valid_case_ids: set[str],
) -> dict[str, dict[str, Any]]:
    """Validate and index model responses by benchmark case ID."""

    if not isinstance(responses, list):
        raise TypeError("responses must be a list.")

    indexed_responses = {}

    for index, response in enumerate(responses):
        if not isinstance(response, dict):
            raise TypeError(f"Response at index {index} must be a dictionary.")

        case_id = response.get("case_id")

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(
                f"Response at index {index} must have a non-empty case_id."
            )

        if case_id not in valid_case_ids:
            raise ValueError(f"Unknown benchmark case ID: {case_id}")

        if case_id in indexed_responses:
            raise ValueError(f"Duplicate response for case: {case_id}")

        has_answer = "answer" in response
        has_error = "error_type" in response

        if has_answer == has_error:
            raise ValueError(
                f"{case_id} must contain exactly one of answer or error_type."
            )

        if has_answer:
            answer = response["answer"]

            if (
                isinstance(answer, bool)
                or not isinstance(answer, (int, float))
                or not math.isfinite(answer)
            ):
                raise ValueError(f"{case_id}: answer must be a finite numeric value.")

        if has_error:
            error_type = response["error_type"]

            if not isinstance(error_type, str) or not error_type.strip():
                raise ValueError(f"{case_id}: error_type must be a non-empty string.")

        indexed_responses[case_id] = response

    return indexed_responses


def evaluate_model_responses(
    model_metadata: dict[str, Any],
    responses: list[dict[str, Any]],
    dataset_path: Path = DATASET_PATH,
) -> dict[str, Any]:
    """
    Evaluate structured external AI model responses.

    This function evaluates reported answers only. It never executes
    model-generated source code or other untrusted instructions.
    """

    _validate_model_metadata(model_metadata)

    dataset = load_evaluation_dataset(dataset_path)
    cases = dataset["test_cases"]

    valid_case_ids = {case["id"] for case in cases}

    indexed_responses = _validate_responses(
        responses,
        valid_case_ids,
    )

    results = []

    for case in cases:
        case_id = case["id"]
        response = indexed_responses.get(case_id)

        result = {
            "test_id": case_id,
            "test_name": case["name"],
            "description": case["description"],
            "category": case["category"],
            "difficulty": case["difficulty"],
            "passed": False,
            "expected": None,
            "actual": None,
            "error": None,
        }

        if response is None:
            result["expected"] = case.get(
                "expected",
                case.get("expected_exception"),
            )
            result["error"] = "No response provided."
            results.append(result)
            continue

        if "expected_exception" in case:
            expected_exception = case["expected_exception"]
            result["expected"] = expected_exception

            if "error_type" in response:
                result["actual"] = response["error_type"]
                result["passed"] = response["error_type"] == expected_exception

                if not result["passed"]:
                    result["error"] = (
                        f"Expected {expected_exception}, "
                        f"received {response['error_type']}."
                    )
            else:
                result["actual"] = response["answer"]
                result["error"] = (
                    f"Expected {expected_exception}, "
                    "but the model returned a numerical answer."
                )

        else:
            expected = case["expected"]
            result["expected"] = expected

            if "answer" in response:
                actual = response["answer"]
                result["actual"] = actual

                result["passed"] = math.isclose(
                    float(actual),
                    float(expected),
                    rel_tol=1e-9,
                    abs_tol=1e-9,
                )

                if not result["passed"]:
                    result["error"] = "Model answer does not match the reference value."
            else:
                result["actual"] = response["error_type"]
                result["error"] = (
                    "Model reported an exception instead of a numerical answer."
                )

        results.append(result)

    total = len(results)
    passed = sum(result["passed"] for result in results)
    failed = total - passed

    category_scores = calculate_group_scores(results, "category")
    difficulty_scores = calculate_group_scores(results, "difficulty")

    return {
        "evaluation_metadata": {
            "provider": model_metadata["provider"],
            "model_name": model_metadata["model_name"],
            "model_version": model_metadata.get("model_version"),
            "prompt_version": model_metadata["prompt_version"],
            "evaluated_at_utc": datetime.now(UTC).isoformat(),
            "python_version": platform.python_version(),
            "evaluation_type": "External AI scientific answer evaluation",
            "dataset_name": dataset["dataset_name"],
            "dataset_version": dataset["dataset_version"],
            "total_test_cases": total,
            "submitted_responses": len(responses),
        },
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "score_percentage": round(
                passed / total * 100,
                2,
            ),
            "missing_responses": total - len(responses),
        },
        "category_scores": category_scores,
        "difficulty_scores": difficulty_scores,
        "test_results": results,
        "evaluation_notice": (
            "This report evaluates structured model answers. "
            "It does not execute or verify model-generated source code."
        ),
    }
