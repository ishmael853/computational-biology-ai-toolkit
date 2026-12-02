import math
import platform
from collections import defaultdict
from datetime import datetime, timezone

from src.bio_toolkit.benchmark_dataset import load_evaluation_dataset


DATASET = load_evaluation_dataset()
TEST_CASES = DATASET["test_cases"]

EXPECTED_EXCEPTIONS = {
    "ValueError": ValueError
}


def calculate_group_scores(results, field):
    """Calculate scores grouped by category or difficulty."""

    grouped = defaultdict(lambda: {"total": 0, "passed": 0})

    for result in results:
        group_name = result[field]
        grouped[group_name]["total"] += 1

        if result["passed"]:
            grouped[group_name]["passed"] += 1

    scores = {}

    for group_name, counts in grouped.items():
        total = counts["total"]
        passed = counts["passed"]

        scores[group_name] = {
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "score_percentage": round(passed / total * 100, 2),
        }

    return scores


def evaluate_candidate(candidate_function, candidate_name="AI candidate"):
    """
    Evaluate a trusted candidate against the scientific dataset.

    Do not use this function to execute untrusted code.
    Candidate code must be reviewed and trusted before evaluation.
    """

    if not callable(candidate_function):
        raise TypeError("candidate_function must be callable.")

    results = []

    for case in TEST_CASES:
        result = {
            "test_id": case["id"],
            "test_name": case["name"],
            "description": case["description"],
            "category": case["category"],
            "difficulty": case["difficulty"],
            "passed": False,
            "expected": None,
            "actual": None,
            "error": None,
        }

        try:
            actual = candidate_function(case["sequence"])

            if "expected_exception" in case:
                expected_exception = EXPECTED_EXCEPTIONS[
                    case["expected_exception"]
                ]

                result["expected"] = expected_exception.__name__
                result["actual"] = actual
                result["error"] = (
                    "Expected an exception, but the candidate returned a value."
                )

            else:
                expected = case["expected"]
                result["expected"] = expected
                result["actual"] = actual

                if (
                    isinstance(actual, (int, float))
                    and not isinstance(actual, bool)
                    and math.isfinite(actual)
                    and 0 <= actual <= 100
                ):
                    result["passed"] = math.isclose(
                        float(actual),
                        expected,
                        rel_tol=1e-9,
                        abs_tol=1e-9,
                    )
                else:
                    result["error"] = (
                        "Candidate returned a non-numeric or out-of-range result."
                    )

                if not result["passed"] and result["error"] is None:
                    result["error"] = (
                        "Result does not match the reference value."
                    )

        except Exception as exc:
            if "expected_exception" in case:
                expected_exception = EXPECTED_EXCEPTIONS[
                    case["expected_exception"]
                ]

                result["expected"] = expected_exception.__name__
                result["actual"] = type(exc).__name__
                result["passed"] = isinstance(exc, expected_exception)

                if not result["passed"]:
                    result["error"] = (
                        f"Expected {expected_exception.__name__}, "
                        f"but received {type(exc).__name__}: {exc}"
                    )

            else:
                result["expected"] = case["expected"]
                result["actual"] = type(exc).__name__
                result["error"] = f"{type(exc).__name__}: {exc}"

        results.append(result)

    total = len(results)
    passed = sum(item["passed"] for item in results)
    failed = total - passed

    category_scores = calculate_group_scores(results, "category")
    difficulty_scores = calculate_group_scores(results, "difficulty")

    typical_score = category_scores.get(
        "typical_input", {"score_percentage": 0}
    )["score_percentage"]

    validation_score = category_scores.get(
        "input_validation", {"score_percentage": 0}
    )["score_percentage"]

    robustness_categories = [
        "input_normalization",
        "ambiguity_support",
        "input_validation",
        "edge_cases",
    ]

    robustness_results = [
        item for item in results
        if item["category"] in robustness_categories
    ]

    robustness_score = (
        sum(item["passed"] for item in robustness_results)
        / len(robustness_results) * 100
        if robustness_results else 0.0
    )

    return {
        "evaluation_metadata": {
            "candidate": candidate_name,
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "evaluation_type": "DNA GC-content correctness",
            "test_suite_version": "3.0",
            "dataset_name": DATASET["dataset_name"],
            "dataset_version": DATASET["dataset_version"],
            "total_test_cases": total,
        },
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "score_percentage": round(
                passed / total * 100, 2
            ) if total else 0.0,
        },
        "reliability_metrics": {
            "typical_input_accuracy": typical_score,
            "robustness_score": round(robustness_score, 2),
            "input_validation_score": validation_score,
        },
        "category_scores": category_scores,
        "difficulty_scores": difficulty_scores,
        "test_results": results,
    }
