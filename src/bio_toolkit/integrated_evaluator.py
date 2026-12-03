import json
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_CODE_WEIGHT = 0.60
DEFAULT_REASONING_WEIGHT = 0.40


def _load_json(path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Report file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        try:
            return json.load(file)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {path}: {exc}") from exc


def _validate_percentage(value, field_name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a numeric percentage.")

    if not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError(f"{field_name} must be between 0 and 100.")

    return float(value)


def _validate_weights(code_weight, reasoning_weight):
    weights = {
        "code_weight": code_weight,
        "reasoning_weight": reasoning_weight,
    }

    for name, value in weights.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be numeric.")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

    # Check for zero weights before checking their sum.
    if code_weight == 0 and reasoning_weight == 0:
        raise ValueError("At least one weight must be greater than zero.")

    if not math.isclose(code_weight + reasoning_weight, 1.0):
        raise ValueError("Code and reasoning weights must add up to 1.0.")


def _prepare_code_candidates(report):
    if not isinstance(report, dict):
        raise ValueError("Code benchmark report must be a JSON object.")

    candidates = report.get("candidate_reports")

    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Code report must contain candidate_reports.")

    prepared = []
    names = set()

    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("Each candidate report must be an object.")

        metadata = candidate.get("evaluation_metadata", {})
        summary = candidate.get("summary", {})

        name = metadata.get("candidate")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Every candidate must have a valid name.")

        if name in names:
            raise ValueError(f"Duplicate candidate name: {name}")
        names.add(name)

        score = _validate_percentage(
            summary.get("score_percentage"),
            f"{name} code score",
        )

        prepared.append(
            {
                "candidate": name,
                "code_score_percentage": score,
                "code_tests": {
                    "total": summary.get("total_tests"),
                    "passed": summary.get("passed"),
                    "failed": summary.get("failed"),
                },
            }
        )

    return prepared


def _prepare_reasoning_cases(report):
    if not isinstance(report, dict):
        raise ValueError("Reasoning report must be a JSON object.")

    cases = report.get("cases")

    if not isinstance(cases, list):
        raise ValueError("Reasoning report must contain a cases list.")

    prepared = []
    case_ids = set()

    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Each reasoning case must be an object.")

        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Every reasoning case must have a valid case_id.")

        if case_id in case_ids:
            raise ValueError(f"Duplicate reasoning case ID: {case_id}")
        case_ids.add(case_id)

        evaluation = case.get("evaluation")
        if not isinstance(evaluation, dict):
            raise ValueError(f"Missing evaluation for reasoning case {case_id}.")

        score = _validate_percentage(
            evaluation.get("score_percentage"),
            f"{case_id} reasoning score",
        )

        errors = evaluation.get("error_categories", [])
        if not isinstance(errors, list) or not all(
            isinstance(error, str) for error in errors
        ):
            raise ValueError(f"Invalid error categories in {case_id}.")

        prepared.append(
            {
                "case_id": case_id,
                "title": case.get("title", ""),
                "reasoning_score_percentage": score,
                "quality_band": evaluation.get("quality_band"),
                "error_categories": sorted(set(errors)),
            }
        )

    return prepared


def integrate_evaluation_reports(
    code_report_path,
    reasoning_report_path,
    output_path=None,
    candidate_reasoning_mapping=None,
    code_weight=DEFAULT_CODE_WEIGHT,
    reasoning_weight=DEFAULT_REASONING_WEIGHT,
):
    """
    Integrate code benchmark and scientific reasoning reports.

    candidate_reasoning_mapping explicitly links candidate names to
    reasoning case IDs, for example:
        {
            "Candidate A": ["RE001"],
            "Candidate B": ["RE002", "RE003"]
        }

    Without an explicit mapping, candidate-level combined scores
    are withheld.
    """
    _validate_weights(code_weight, reasoning_weight)

    code_report = _load_json(code_report_path)
    reasoning_report = _load_json(reasoning_report_path)

    candidates = _prepare_code_candidates(code_report)
    reasoning_cases = _prepare_reasoning_cases(reasoning_report)

    candidate_names = {item["candidate"] for item in candidates}
    case_ids = {item["case_id"] for item in reasoning_cases}
    case_lookup = {item["case_id"]: item for item in reasoning_cases}

    if candidate_reasoning_mapping is None:
        candidate_reasoning_mapping = {}

    if not isinstance(candidate_reasoning_mapping, dict):
        raise ValueError("Candidate reasoning mapping must be a dictionary.")

    for candidate_name, mapped_ids in candidate_reasoning_mapping.items():
        if candidate_name not in candidate_names:
            raise ValueError(
                f"Unknown candidate in reasoning mapping: {candidate_name}"
            )

        if not isinstance(mapped_ids, list) or not mapped_ids:
            raise ValueError(
                f"Reasoning case mapping for {candidate_name} must be a non-empty list."
            )

        if len(mapped_ids) != len(set(mapped_ids)):
            raise ValueError(f"Duplicate reasoning case mapping for {candidate_name}.")

        unknown_ids = set(mapped_ids) - case_ids
        if unknown_ids:
            raise ValueError(
                f"Unknown reasoning case IDs for {candidate_name}: "
                f"{sorted(unknown_ids)}"
            )

    candidate_results = []

    for candidate in candidates:
        name = candidate["candidate"]
        mapped_ids = candidate_reasoning_mapping.get(name, [])

        reasoning_scores = [
            case_lookup[case_id]["reasoning_score_percentage"] for case_id in mapped_ids
        ]

        reasoning_score = (
            sum(reasoning_scores) / len(reasoning_scores) if reasoning_scores else None
        )

        mapped_errors = sorted(
            {
                error
                for case_id in mapped_ids
                for error in case_lookup[case_id]["error_categories"]
            }
        )

        combined_score = None
        if reasoning_score is not None:
            combined_score = round(
                candidate["code_score_percentage"] * code_weight
                + reasoning_score * reasoning_weight,
                2,
            )

        candidate_results.append(
            {
                **candidate,
                "linked_reasoning_case_ids": mapped_ids,
                "reasoning_score_percentage": (
                    round(reasoning_score, 2) if reasoning_score is not None else None
                ),
                "combined_quality_score": combined_score,
                "combined_quality_band": (
                    _quality_band(combined_score)
                    if combined_score is not None
                    else None
                ),
                "error_categories": mapped_errors,
                "assessment_status": (
                    "complete"
                    if combined_score is not None
                    else "reasoning_assessment_not_linked"
                ),
            }
        )

    combined_leaderboard = sorted(
        [
            item
            for item in candidate_results
            if item["combined_quality_score"] is not None
        ],
        key=lambda item: item["combined_quality_score"],
        reverse=True,
    )

    for rank, candidate in enumerate(combined_leaderboard, start=1):
        candidate["combined_rank"] = rank

    for candidate in candidate_results:
        if candidate["combined_quality_score"] is None:
            candidate["combined_rank"] = None

    code_leaderboard = sorted(
        candidate_results,
        key=lambda item: item["code_score_percentage"],
        reverse=True,
    )

    reasoning_leaderboard = sorted(
        reasoning_cases,
        key=lambda item: item["reasoning_score_percentage"],
        reverse=True,
    )

    all_errors = Counter(
        error for case in reasoning_cases for error in case["error_categories"]
    )

    report = {
        "report_version": "1.0",
        "evaluation_suite": "Integrated Scientific AI Evaluation",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scoring_weights": {
            "code_correctness": code_weight,
            "scientific_reasoning": reasoning_weight,
        },
        "summary": {
            "code_candidate_count": len(candidate_results),
            "reasoning_case_count": len(reasoning_cases),
            "candidates_with_combined_scores": len(combined_leaderboard),
            "candidates_without_linked_reasoning": (
                len(candidate_results) - len(combined_leaderboard)
            ),
            "reasoning_average_score": (
                round(
                    sum(case["reasoning_score_percentage"] for case in reasoning_cases)
                    / len(reasoning_cases),
                    2,
                )
                if reasoning_cases
                else None
            ),
        },
        "candidate_results": candidate_results,
        "leaderboards": {
            "code_correctness": [
                {
                    "rank": rank,
                    "candidate": item["candidate"],
                    "score_percentage": item["code_score_percentage"],
                }
                for rank, item in enumerate(code_leaderboard, start=1)
            ],
            "scientific_reasoning": [
                {
                    "rank": rank,
                    "case_id": item["case_id"],
                    "title": item["title"],
                    "score_percentage": item["reasoning_score_percentage"],
                }
                for rank, item in enumerate(reasoning_leaderboard, start=1)
            ],
            "combined_candidate_quality": [
                {
                    "rank": rank,
                    "candidate": item["candidate"],
                    "score_percentage": item["combined_quality_score"],
                    "quality_band": item["combined_quality_band"],
                }
                for rank, item in enumerate(combined_leaderboard, start=1)
            ],
        },
        "reasoning_assessments": reasoning_cases,
        "error_analysis": {
            "total_error_occurrences": sum(all_errors.values()),
            "error_category_counts": dict(sorted(all_errors.items())),
        },
        "evaluation_notice": (
            "Code benchmark results measure performance on the supplied "
            "test dataset. Reasoning scores represent supplied rubric "
            "assessments and are not independently verified scientific "
            "judgments. Candidate-level combined scores are calculated "
            "only when reasoning cases are explicitly linked to candidates."
        ),
    }

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        with output.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4, ensure_ascii=False)

    return report


def _quality_band(score):
    if score >= 90:
        return "excellent"
    if score >= 75:
        return "strong"
    if score >= 60:
        return "developing"
    return "poor"
