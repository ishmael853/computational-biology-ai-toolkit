import json
from pathlib import Path


RUBRIC_WEIGHTS = {
    "scientific_correctness": 0.40,
    "reasoning_quality": 0.25,
    "completeness": 0.20,
    "reproducibility": 0.15,
}

ERROR_CATEGORIES = {
    "scientific_inaccuracy",
    "incorrect_calculation",
    "unsupported_conclusion",
    "invalid_assumption",
    "methodological_error",
    "incomplete_explanation",
    "reproducibility_issue",
}

QUALITY_BANDS = (
    (90, "excellent"),
    (75, "strong"),
    (60, "developing"),
    (0, "poor"),
)


def _validate_assessment(scores, error_categories):
    if not isinstance(scores, dict):
        raise TypeError("scores must be a dictionary.")

    required = set(RUBRIC_WEIGHTS)
    supplied = set(scores)

    missing = required - supplied
    unexpected = supplied - required

    if missing:
        raise ValueError(f"Missing rubric dimensions: {sorted(missing)}")

    if unexpected:
        raise ValueError(f"Unknown rubric dimensions: {sorted(unexpected)}")

    for dimension, score in scores.items():
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise TypeError(f"{dimension} must be a numeric score.")

        if not 0 <= score <= 5:
            raise ValueError(f"{dimension} must be between 0 and 5.")

    if not isinstance(error_categories, list):
        raise TypeError("error_categories must be a list.")

    if len(error_categories) != len(set(error_categories)):
        raise ValueError("error_categories must not contain duplicates.")

    unknown_errors = set(error_categories) - ERROR_CATEGORIES
    if unknown_errors:
        raise ValueError(
            f"Unknown error categories: {sorted(unknown_errors)}"
        )


def _quality_band(score_percentage):
    for minimum, band in QUALITY_BANDS:
        if score_percentage >= minimum:
            return band
    return "poor"


def evaluate_response(scores, error_categories=None, notes=""):
    """
    Evaluate a scientific response using a predefined weighted rubric.

    Scores must be supplied by a human evaluator or another validated
    assessment process. This function calculates and validates the result;
    it does not independently verify scientific claims.
    """
    if error_categories is None:
        error_categories = []

    _validate_assessment(scores, error_categories)

    if not isinstance(notes, str):
        raise TypeError("notes must be a string.")

    dimension_results = {}
    total_percentage = 0.0

    for dimension, weight in RUBRIC_WEIGHTS.items():
        score = float(scores[dimension])
        contribution = (score / 5.0) * weight * 100.0
        total_percentage += contribution

        dimension_results[dimension] = {
            "score": score,
            "maximum_score": 5,
            "weight_percentage": weight * 100,
            "weighted_contribution": round(contribution, 2),
        }

    total_percentage = round(total_percentage, 2)

    return {
        "rubric_version": "1.0",
        "dimension_results": dimension_results,
        "score_percentage": total_percentage,
        "quality_band": _quality_band(total_percentage),
        "error_categories": list(error_categories),
        "error_count": len(error_categories),
        "notes": notes,
    }


def validate_reasoning_dataset(dataset):
    if not isinstance(dataset, dict):
        raise TypeError("Dataset must be a dictionary.")

    if dataset.get("schema_version") != "1.0":
        raise ValueError("Unsupported or missing dataset schema_version.")

    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Dataset must contain a non-empty cases list.")

    seen_ids = set()

    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise TypeError(f"Case at index {index} must be a dictionary.")

        for field in ("case_id", "title", "response_summary", "assessment"):
            if field not in case:
                raise ValueError(
                    f"Case at index {index} is missing '{field}'."
                )

        case_id = case["case_id"]
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Every case_id must be a non-empty string.")

        if case_id in seen_ids:
            raise ValueError(f"Duplicate case_id: {case_id}")

        seen_ids.add(case_id)

        if not isinstance(case["title"], str) or not case["title"].strip():
            raise ValueError(f"{case_id}: title must be a non-empty string.")

        if not isinstance(case["response_summary"], str):
            raise TypeError(f"{case_id}: response_summary must be a string.")

        assessment = case["assessment"]
        if not isinstance(assessment, dict):
            raise TypeError(f"{case_id}: assessment must be a dictionary.")

        evaluate_response(
            scores=assessment.get("scores"),
            error_categories=assessment.get("error_categories", []),
            notes=assessment.get("notes", ""),
        )

    return True


def load_reasoning_dataset(dataset_path):
    path = Path(dataset_path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with path.open("r", encoding="utf-8-sig") as file:
        dataset = json.load(file)

    validate_reasoning_dataset(dataset)
    return dataset


def evaluate_reasoning_dataset(dataset):
    validate_reasoning_dataset(dataset)

    results = []

    for case in dataset["cases"]:
        assessment = case["assessment"]

        result = evaluate_response(
            scores=assessment["scores"],
            error_categories=assessment.get("error_categories", []),
            notes=assessment.get("notes", ""),
        )

        results.append({
            "case_id": case["case_id"],
            "title": case["title"],
            "response_summary": case["response_summary"],
            "evaluation": result,
        })

    average_score = round(
        sum(item["evaluation"]["score_percentage"] for item in results)
        / len(results),
        2,
    )

    return {
        "report_version": "1.0",
        "rubric_version": "1.0",
        "case_count": len(results),
        "average_score_percentage": average_score,
        "cases": results,
        "evaluation_notice": (
            "Scores represent supplied rubric assessments. "
            "They are not independently verified scientific judgments."
        ),
    }


def evaluate_reasoning_dataset_file(dataset_path):
    dataset = load_reasoning_dataset(dataset_path)
    return evaluate_reasoning_dataset(dataset)


def save_reasoning_report(report, output_path):
    """Validate and save a reasoning evaluation report as JSON."""
    if not isinstance(report, dict):
        raise TypeError("report must be a dictionary.")

    required_fields = {
        "report_version",
        "rubric_version",
        "case_count",
        "average_score_percentage",
        "cases",
    }

    missing = required_fields - set(report)
    if missing:
        raise ValueError(f"Report is missing fields: {sorted(missing)}")

    cases = report["cases"]
    if not isinstance(cases, list):
        raise TypeError("report cases must be a list.")

    if (
        isinstance(report["case_count"], bool)
        or not isinstance(report["case_count"], int)
        or report["case_count"] != len(cases)
    ):
        raise ValueError("case_count must match the number of cases.")

    average = report["average_score_percentage"]
    if (
        isinstance(average, bool)
        or not isinstance(average, (int, float))
        or not 0 <= average <= 100
    ):
        raise ValueError("average_score_percentage must be between 0 and 100.")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)

    return path
