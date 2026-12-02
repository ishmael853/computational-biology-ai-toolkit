import math
import platform
from datetime import datetime, timezone


TEST_CASES = [
    {
        "name": "balanced_dna",
        "category": "typical_input",
        "sequence": "ATGC",
        "expected": 50.0,
    },
    {
        "name": "gc_rich_dna",
        "category": "typical_input",
        "sequence": "GGGCCC",
        "expected": 100.0,
    },
    {
        "name": "at_rich_dna",
        "category": "typical_input",
        "sequence": "ATAT",
        "expected": 0.0,
    },
    {
        "name": "lowercase_dna",
        "category": "input_normalization",
        "sequence": "atgc",
        "expected": 50.0,
    },
    {
        "name": "invalid_nucleotide",
        "category": "input_validation",
        "sequence": "ATGX",
        "expected_exception": ValueError,
    },
    {
        "name": "empty_sequence",
        "category": "input_validation",
        "sequence": "",
        "expected_exception": ValueError,
    },
]


def evaluate_candidate(candidate_function, candidate_name="AI candidate"):
    """
    Evaluate a candidate function against predefined reference cases.

    Candidate code must be trusted before it is imported and evaluated.
    """

    results = []

    for case in TEST_CASES:
        result = {
            "test_name": case["name"],
            "category": case["category"],
            "passed": False,
            "expected": None,
            "actual": None,
            "error": None,
        }

        try:
            actual = candidate_function(case["sequence"])

            if "expected_exception" in case:
                result["expected"] = (
                    case["expected_exception"].__name__
                )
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
                    result["error"] = "Result does not match the reference value."

        except Exception as exc:
            if "expected_exception" in case:
                expected_exception = case["expected_exception"]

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

    score = (passed / total) * 100 if total else 0.0

    return {
        "evaluation_metadata": {
            "candidate": candidate_name,
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "evaluation_type": "DNA GC-content correctness",
        },
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "score_percentage": round(score, 2),
        },
        "test_results": results,
    }
