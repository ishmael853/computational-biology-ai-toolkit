import copy
from datetime import UTC, datetime, timedelta
from statistics import mean, median, pstdev

import pytest

from bio_toolkit.ai_benchmark_repeatability import (
    analyze_ai_benchmark_repeatability,
)
from bio_toolkit.benchmark_dataset import load_evaluation_dataset
from bio_toolkit.external_model_evaluator import evaluate_model_responses

BASE_TIMESTAMP = datetime(2026, 12, 1, tzinfo=UTC)


def build_report(
    *,
    run_number=0,
    incorrect_case_ids=None,
    invalid_case_ids=None,
    provider_error_ids=None,
    missing_case_ids=None,
    incorrect_answers=None,
    duration=10.5,
    usage_totals=None,
    model_name="qwen2.5:3b",
    model_version=None,
    provider="Ollama",
    prompt_version="gc-content-v2",
):
    dataset = load_evaluation_dataset()
    cases = dataset["test_cases"]

    incorrect_case_ids = set(incorrect_case_ids or [])
    invalid_case_ids = set(invalid_case_ids or [])
    provider_error_ids = set(provider_error_ids or [])
    missing_case_ids = set(missing_case_ids or [])
    incorrect_answers = incorrect_answers or {}

    responses = []

    for case in cases:
        case_id = case["id"]

        if case_id in missing_case_ids:
            continue

        if case_id in provider_error_ids:
            response = {"case_id": case_id, "error_type": "ProviderError"}
        elif case_id in invalid_case_ids:
            response = {
                "case_id": case_id,
                "error_type": "InvalidModelResponse",
            }
        elif case_id in incorrect_answers:
            response = {
                "case_id": case_id,
                "answer": incorrect_answers[case_id],
            }
        elif case_id in incorrect_case_ids:
            response = {"case_id": case_id, "answer": 0.0}
        elif "expected_exception" in case:
            response = {
                "case_id": case_id,
                "error_type": case["expected_exception"],
            }
        else:
            response = {
                "case_id": case_id,
                "answer": case["expected"],
            }

        responses.append(response)

    model_metadata = {
        "provider": provider,
        "model_name": model_name,
        "prompt_version": prompt_version,
    }

    if model_version is not None:
        model_metadata["model_version"] = model_version

    report = evaluate_model_responses(
        model_metadata=model_metadata,
        responses=responses,
    )

    report["evaluation_metadata"]["evaluated_at_utc"] = (
        BASE_TIMESTAMP + timedelta(minutes=run_number)
    ).isoformat()

    report["execution"] = {
        "provider": provider,
        "model_name": model_name,
        "prompt_version": prompt_version,
        "timeout_seconds": 120,
        "duration_seconds": duration,
        "cases_submitted": len(responses),
        "dataset_cases": len(cases),
        "successful_generations": len(responses) - len(provider_error_ids),
        "observed_providers": [provider],
        "observed_models": [model_name],
        "usage_totals": (
            usage_totals
            if usage_totals is not None
            else {
                "prompt_eval_count": 100,
                "eval_count": 50,
            }
        ),
        "finish_reasons": {"stop": len(responses)},
        "provider_errors": [
            {
                "case_id": case_id,
                "error_type": "AIProviderError",
                "message": "Provider request failed.",
            }
            for case_id in sorted(provider_error_ids)
        ],
    }

    return report


def test_analyzes_multiple_compatible_runs():
    result = analyze_ai_benchmark_repeatability(
        [
            build_report(run_number=0),
            build_report(run_number=1),
        ]
    )

    assert result["repeatability_version"] == "1.0"
    assert result["model"]["model_name"] == "qwen2.5:3b"
    assert result["dataset"]["version"] == "3.0"
    assert result["run_count"] == 2
    assert result["accuracy"]["mean"] == 100.0
    assert result["accuracy"]["unstable"] is False


def test_calculates_accuracy_statistics():
    reports = [
        build_report(run_number=0),
        build_report(run_number=1, incorrect_case_ids={"DNA001"}),
        build_report(
            run_number=2,
            incorrect_case_ids={"DNA001", "DNA002"},
        ),
    ]

    result = analyze_ai_benchmark_repeatability(reports)
    scores = [report["summary"]["score_percentage"] for report in reports]
    accuracy = result["accuracy"]

    assert accuracy["mean"] == round(mean(scores), 6)
    assert accuracy["median"] == round(median(scores), 6)
    assert accuracy["minimum"] == round(min(scores), 6)
    assert accuracy["maximum"] == round(max(scores), 6)
    assert accuracy["range"] == round(max(scores) - min(scores), 6)
    assert accuracy["standard_deviation"] == round(pstdev(scores), 6)
    assert accuracy["unstable"] is True


def test_identifies_case_level_pass_rate_variation():
    result = analyze_ai_benchmark_repeatability(
        [
            build_report(run_number=0),
            build_report(
                run_number=1,
                incorrect_case_ids={"DNA001"},
            ),
        ]
    )

    case = next(
        item
        for item in result["case_repeatability"]["cases"]
        if item["test_id"] == "DNA001"
    )

    assert case["runs"] == 2
    assert case["passed"] == 1
    assert case["failed"] == 1
    assert case["pass_rate_percentage"] == 50.0
    assert case["unstable"] is True
    assert "DNA001" in result["case_repeatability"]["unstable_case_ids"]


def test_identifies_inconsistent_outputs_even_when_both_fail():
    reports = [
        build_report(
            run_number=0,
            incorrect_answers={"DNA001": 0.0},
        ),
        build_report(
            run_number=1,
            incorrect_answers={"DNA001": 25.0},
        ),
    ]

    result = analyze_ai_benchmark_repeatability(reports)

    case = next(
        item
        for item in result["case_repeatability"]["cases"]
        if item["test_id"] == "DNA001"
    )

    assert case["passed"] == 0
    assert case["pass_rate_percentage"] == 0.0
    assert case["output_consistent"] is False
    assert case["unstable"] is True


def test_identifies_stable_case_outputs():
    result = analyze_ai_benchmark_repeatability(
        [
            build_report(run_number=0),
            build_report(run_number=1),
        ]
    )

    assert result["case_repeatability"]["unstable_case_count"] == 0
    assert (
        result["case_repeatability"]["stable_cases"]
        == (result["case_repeatability"]["case_count"])
    )


def test_reports_operational_failures_separately():
    report = build_report(
        run_number=0,
        provider_error_ids={"DNA001"},
        invalid_case_ids={"DNA002"},
        missing_case_ids={"DNA003"},
        incorrect_case_ids={"DNA004"},
    )

    result = analyze_ai_benchmark_repeatability(
        [
            report,
            build_report(run_number=1),
        ]
    )

    operational = result["operational_reliability"]

    assert operational["provider_failures"] == 1
    assert operational["invalid_responses"] == 1
    assert operational["missing_responses"] == 1
    assert operational["incorrect_answers"] == 1
    assert operational["successful_generations"] == (
        report["execution"]["successful_generations"] + 15
    )


def test_calculates_duration_statistics():
    reports = [
        build_report(run_number=0, duration=5.0),
        build_report(run_number=1, duration=10.0),
        build_report(run_number=2, duration=15.0),
    ]

    result = analyze_ai_benchmark_repeatability(reports)
    duration = result["operational_reliability"]["duration_seconds"]

    assert duration["mean"] == 10.0
    assert duration["median"] == 10.0
    assert duration["minimum"] == 5.0
    assert duration["maximum"] == 15.0
    assert duration["range"] == 10.0


def test_calculates_usage_statistics():
    reports = [
        build_report(
            run_number=0,
            usage_totals={"prompt_eval_count": 100, "eval_count": 50},
        ),
        build_report(
            run_number=1,
            usage_totals={"prompt_eval_count": 200, "eval_count": 100},
        ),
    ]

    result = analyze_ai_benchmark_repeatability(reports)
    usage = result["operational_reliability"]["usage_metrics"]

    assert usage["prompt_eval_count"]["mean"] == 150.0
    assert usage["eval_count"]["mean"] == 75.0
    assert usage["prompt_eval_count"]["runs_available"] == 2


def test_usage_statistics_support_metrics_available_in_only_some_runs():
    reports = [
        build_report(
            run_number=0,
            usage_totals={"prompt_eval_count": 100},
        ),
        build_report(
            run_number=1,
            usage_totals={"eval_count": 50},
        ),
    ]

    result = analyze_ai_benchmark_repeatability(reports)
    usage = result["operational_reliability"]["usage_metrics"]

    assert usage["prompt_eval_count"]["runs_available"] == 1
    assert usage["prompt_eval_count"]["mean"] == 100.0
    assert usage["eval_count"]["runs_available"] == 1
    assert usage["eval_count"]["mean"] == 50.0


def test_preserves_input_reports_without_mutation():
    reports = [
        build_report(run_number=0),
        build_report(run_number=1),
    ]
    original = copy.deepcopy(reports)

    analyze_ai_benchmark_repeatability(reports)

    assert reports == original


def test_rejects_non_list_input():
    with pytest.raises(ValueError, match="At least two benchmark runs"):
        analyze_ai_benchmark_repeatability("invalid")


def test_rejects_fewer_than_two_runs():
    with pytest.raises(ValueError, match="At least two benchmark runs"):
        analyze_ai_benchmark_repeatability([build_report()])


def test_rejects_duplicate_run_timestamps():
    first = build_report(run_number=0)
    second = copy.deepcopy(first)

    with pytest.raises(ValueError, match="Duplicate benchmark run timestamp"):
        analyze_ai_benchmark_repeatability([first, second])


@pytest.mark.parametrize(
    ("timestamp", "message"),
    [
        ("", "non-empty string"),
        ("not-a-timestamp", "valid ISO timestamp"),
        ("2026-12-01T00:00:00", "include a timezone"),
    ],
)
def test_rejects_invalid_run_timestamps(timestamp, message):
    first = build_report(run_number=0)
    second = build_report(run_number=1)
    second["evaluation_metadata"]["evaluated_at_utc"] = timestamp

    with pytest.raises(ValueError, match=message):
        analyze_ai_benchmark_repeatability([first, second])


@pytest.mark.parametrize(
    "field",
    [
        "provider",
        "model_name",
        "prompt_version",
    ],
)
def test_rejects_incompatible_model_identity(field):
    first = build_report(run_number=0)
    second = build_report(run_number=1)

    second["evaluation_metadata"][field] = "different-value"
    second["execution"][field] = "different-value"

    with pytest.raises(ValueError, match="different provider, model"):
        analyze_ai_benchmark_repeatability([first, second])


def test_rejects_incompatible_model_versions():
    first = build_report(run_number=0, model_version="1.0")
    second = build_report(run_number=1, model_version="2.0")

    with pytest.raises(ValueError, match="different provider, model"):
        analyze_ai_benchmark_repeatability([first, second])


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("dataset_name", "different dataset name"),
        ("dataset_version", "different dataset version"),
    ],
)
def test_rejects_incompatible_datasets(field, message):
    first = build_report(run_number=0)
    second = build_report(run_number=1)

    second["evaluation_metadata"][field] = "different-dataset"

    with pytest.raises(ValueError, match=message):
        analyze_ai_benchmark_repeatability([first, second])


def test_rejects_incompatible_execution_prompt_version():
    first = build_report(run_number=0)
    second = build_report(run_number=1)
    second["execution"]["prompt_version"] = "different-prompt"
    second["evaluation_metadata"]["prompt_version"] = "different-prompt"

    with pytest.raises(ValueError, match="different provider, model"):
        analyze_ai_benchmark_repeatability([first, second])


def test_rejects_incompatible_case_signatures():
    first = build_report(run_number=0)
    second = build_report(run_number=1)
    second["test_results"][0]["description"] = "Changed test description"

    with pytest.raises(ValueError, match="incompatible benchmark test cases"):
        analyze_ai_benchmark_repeatability([first, second])


def test_rejects_malformed_report():
    with pytest.raises(ValueError):
        analyze_ai_benchmark_repeatability(
            [
                {},
                build_report(run_number=1),
            ]
        )


def test_includes_repeatability_notice():
    result = analyze_ai_benchmark_repeatability(
        [
            build_report(run_number=0),
            build_report(run_number=1),
        ]
    )

    assert "scientific correctness" in result["repeatability_notice"]
    assert "operational variability" in result["repeatability_notice"]
