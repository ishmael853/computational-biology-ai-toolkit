import copy

import pytest

from bio_toolkit.ai_model_comparison import compare_ai_model_reports
from bio_toolkit.benchmark_dataset import load_evaluation_dataset
from bio_toolkit.external_model_evaluator import evaluate_model_responses


def build_report(
    model_name,
    *,
    prompt_version="gc-content-v2",
    incorrect_case_ids=None,
    invalid_case_ids=None,
    provider_error_ids=None,
    missing_case_ids=None,
):
    dataset = load_evaluation_dataset()
    cases = dataset["test_cases"]

    incorrect_case_ids = set(incorrect_case_ids or [])
    invalid_case_ids = set(invalid_case_ids or [])
    provider_error_ids = set(provider_error_ids or [])
    missing_case_ids = set(missing_case_ids or [])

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

    report = evaluate_model_responses(
        model_metadata={
            "provider": "Ollama",
            "model_name": model_name,
            "prompt_version": prompt_version,
        },
        responses=responses,
    )

    report["execution"] = {
        "provider": "Ollama",
        "model_name": model_name,
        "prompt_version": prompt_version,
        "timeout_seconds": 120,
        "duration_seconds": 10.5,
        "cases_submitted": len(responses),
        "dataset_cases": len(cases),
        "successful_generations": len(responses) - len(provider_error_ids),
        "observed_providers": ["Ollama"],
        "observed_models": [model_name],
        "usage_totals": {
            "prompt_eval_count": 100,
            "eval_count": 50,
        },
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


def assert_report_rejected(report, match):
    with pytest.raises(ValueError, match=match):
        compare_ai_model_reports(
            [
                report,
                build_report("second-model"),
            ]
        )


def test_compares_two_compatible_model_reports():
    comparison = compare_ai_model_reports(
        [
            build_report("qwen2.5:1.5b"),
            build_report("qwen2.5:3b"),
        ]
    )

    assert comparison["comparison_version"] == "1.0"
    assert comparison["dataset"]["version"] == "3.0"
    assert comparison["model_count"] == 2
    assert len(comparison["model_comparison"]) == 2


def test_models_are_sorted_by_accuracy():
    accurate = build_report("accurate-model")
    weaker = build_report(
        "weaker-model",
        incorrect_case_ids={"DNA001", "DNA002"},
    )

    comparison = compare_ai_model_reports([weaker, accurate])
    models = comparison["model_comparison"]

    assert models[0]["model_name"] == "accurate-model"
    assert models[0]["accuracy_percentage"] == 100.0
    assert models[1]["model_name"] == "weaker-model"
    assert models[1]["accuracy_percentage"] < 100.0


def test_reports_incorrect_answers_separately():
    report = build_report(
        "test-model",
        incorrect_case_ids={"DNA001"},
    )

    result = compare_ai_model_reports([report, build_report("second-model")])

    model = next(
        item
        for item in result["model_comparison"]
        if item["model_name"] == "test-model"
    )

    assert model["incorrect_answers"] == 1
    assert model["provider_failures"] == 0
    assert model["invalid_responses"] == 0
    assert model["missing_responses"] == 0


def test_reports_provider_failures_separately():
    report = build_report(
        "test-model",
        provider_error_ids={"DNA001"},
    )

    result = compare_ai_model_reports([report, build_report("second-model")])

    model = next(
        item
        for item in result["model_comparison"]
        if item["model_name"] == "test-model"
    )

    assert model["provider_failures"] == 1
    assert model["incorrect_answers"] == 0
    assert model["successful_generations"] == 14


def test_reports_invalid_responses_separately():
    report = build_report(
        "test-model",
        invalid_case_ids={"DNA001"},
    )

    result = compare_ai_model_reports([report, build_report("second-model")])

    model = next(
        item
        for item in result["model_comparison"]
        if item["model_name"] == "test-model"
    )

    assert model["invalid_responses"] == 1
    assert model["provider_failures"] == 0
    assert model["incorrect_answers"] == 0


def test_reports_missing_responses_separately():
    report = build_report(
        "test-model",
        missing_case_ids={"DNA001"},
    )

    result = compare_ai_model_reports([report, build_report("second-model")])

    model = next(
        item
        for item in result["model_comparison"]
        if item["model_name"] == "test-model"
    )

    assert model["missing_responses"] == 1
    assert model["incorrect_answers"] == 0


def test_includes_execution_duration_and_usage():
    comparison = compare_ai_model_reports(
        [
            build_report("first-model"),
            build_report("second-model"),
        ]
    )

    model = comparison["model_comparison"][0]

    assert model["duration_seconds"] == 10.5
    assert model["usage_totals"]["prompt_eval_count"] == 100
    assert model["usage_totals"]["eval_count"] == 50


def test_uses_empty_usage_totals_when_not_available():
    first = build_report("first-model")
    second = build_report("second-model")
    first["execution"].pop("usage_totals")

    comparison = compare_ai_model_reports([first, second])

    first_model = next(
        item
        for item in comparison["model_comparison"]
        if item["model_name"] == "first-model"
    )

    assert first_model["usage_totals"] == {}


def test_rejects_fewer_than_two_reports():
    with pytest.raises(ValueError, match="At least two"):
        compare_ai_model_reports([build_report("only-model")])


def test_rejects_non_list_reports():
    with pytest.raises(ValueError, match="At least two"):
        compare_ai_model_reports(None)


def test_rejects_non_dictionary_report():
    with pytest.raises(ValueError, match="must be a dictionary"):
        compare_ai_model_reports(
            [
                "invalid-report",
                build_report("second-model"),
            ]
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("evaluation_metadata", None, "evaluation_metadata"),
        ("summary", None, "summary must be a dictionary"),
        ("test_results", None, "test results"),
        ("test_results", [], "test results"),
        ("execution", None, "execution metadata"),
    ],
)
def test_rejects_invalid_report_sections(field, value, message):
    report = build_report("first-model")
    report[field] = value

    assert_report_rejected(report, message)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provider", ""),
        ("model_name", None),
        ("prompt_version", "  "),
        ("dataset_name", ""),
        ("dataset_version", None),
    ],
)
def test_rejects_invalid_evaluation_metadata(field, value):
    report = build_report("first-model")
    report["evaluation_metadata"][field] = value

    assert_report_rejected(report, "metadata field")


@pytest.mark.parametrize(
    "field",
    [
        "provider",
        "model_name",
        "prompt_version",
        "duration_seconds",
        "cases_submitted",
        "dataset_cases",
        "successful_generations",
        "provider_errors",
    ],
)
def test_rejects_missing_required_execution_fields(field):
    report = build_report("first-model")
    report["execution"].pop(field)

    assert_report_rejected(report, "Execution metadata is missing")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provider", ""),
        ("model_name", None),
        ("prompt_version", "  "),
    ],
)
def test_rejects_invalid_execution_strings(field, value):
    report = build_report("first-model")
    report["execution"][field] = value

    assert_report_rejected(report, "Execution field")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provider", "OtherProvider"),
        ("model_name", "other-model"),
        ("prompt_version", "other-prompt"),
    ],
)
def test_rejects_execution_metadata_mismatch(field, value):
    report = build_report("first-model")
    report["execution"][field] = value

    assert_report_rejected(report, "metadata disagree")


@pytest.mark.parametrize(
    "duration",
    [
        True,
        "10",
        -1,
        float("inf"),
        float("nan"),
    ],
)
def test_rejects_invalid_execution_duration(duration):
    report = build_report("first-model")
    report["execution"]["duration_seconds"] = duration

    assert_report_rejected(report, "duration")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cases_submitted", True),
        ("cases_submitted", -1),
        ("dataset_cases", -1),
        ("successful_generations", -1),
        ("successful_generations", True),
    ],
)
def test_rejects_invalid_execution_counts(field, value):
    report = build_report("first-model")
    report["execution"][field] = value

    assert_report_rejected(report, "nonnegative integer")


def test_rejects_dataset_case_count_mismatch():
    report = build_report("first-model")
    report["execution"]["dataset_cases"] -= 1

    assert_report_rejected(report, "dataset_cases does not match")


def test_rejects_submitted_response_metadata_mismatch():
    report = build_report("first-model")
    report["evaluation_metadata"]["submitted_responses"] -= 1

    assert_report_rejected(report, "Submitted response counts")


def test_rejects_total_dataset_metadata_mismatch():
    report = build_report("first-model")
    report["evaluation_metadata"]["total_test_cases"] -= 1

    assert_report_rejected(report, "Dataset case counts")


def test_rejects_successful_generations_exceeding_submitted_cases():
    report = build_report("first-model")
    report["execution"]["successful_generations"] += 1

    assert_report_rejected(report, "exceed submitted cases")


@pytest.mark.parametrize(
    "provider_errors",
    [
        None,
        ["invalid"],
        [{"case_id": ""}],
        [{"case_id": 123}],
        [{"case_id": "DNA001"}, {"case_id": "DNA001"}],
    ],
)
def test_rejects_invalid_provider_error_records(provider_errors):
    report = build_report("first-model")
    report["execution"]["provider_errors"] = provider_errors

    assert_report_rejected(
        report,
        r"provider_errors|Each provider error|Provider error|Duplicate provider error",
    )


def test_rejects_inconsistent_generation_and_provider_error_counts():
    report = build_report(
        "first-model",
        provider_error_ids={"DNA001"},
    )
    report["execution"]["successful_generations"] -= 1

    assert_report_rejected(report, "Generation and provider error counts")


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (True, "total_tests"),
        (-1, "total_tests"),
        ("15", "total_tests"),
    ],
)
def test_rejects_invalid_summary_total(value, message):
    report = build_report("first-model")
    report["summary"]["total_tests"] = value

    assert_report_rejected(report, message)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("passed", True),
        ("passed", -1),
        ("failed", -1),
        ("missing_responses", -1),
    ],
)
def test_rejects_invalid_summary_counts(field, value):
    report = build_report("first-model")
    report["summary"][field] = value

    assert_report_rejected(report, "nonnegative integer")


@pytest.mark.parametrize(
    "score",
    [
        True,
        "100",
        -1,
        101,
        float("inf"),
        float("nan"),
    ],
)
def test_rejects_invalid_summary_score(score):
    report = build_report("first-model")
    report["summary"]["score_percentage"] = score

    assert_report_rejected(report, "score_percentage")


def test_rejects_summary_total_test_mismatch():
    report = build_report("first-model")
    report["summary"]["total_tests"] -= 1

    assert_report_rejected(report, "total_tests does not match")


def test_rejects_inconsistent_summary_counts():
    report = build_report("first-model")
    report["summary"]["passed"] += 1

    assert_report_rejected(report, "passed and failed")


def test_rejects_inconsistent_submitted_and_missing_counts():
    report = build_report("first-model")
    report["summary"]["missing_responses"] = 1

    assert_report_rejected(report, "Submitted and missing response counts")


def test_rejects_inaccurate_summary_score():
    report = build_report("first-model")
    report["summary"]["score_percentage"] = 99.0

    assert_report_rejected(report, "score_percentage does not match")


def test_rejects_non_dictionary_test_result():
    report = build_report("first-model")
    report["test_results"][0] = "invalid"

    assert_report_rejected(report, "Each test result")


@pytest.mark.parametrize(
    "field",
    [
        "test_id",
        "test_name",
        "description",
        "category",
        "difficulty",
        "expected",
    ],
)
def test_rejects_test_result_missing_required_field(field):
    report = build_report("first-model")
    report["test_results"][0].pop(field)

    assert_report_rejected(report, f"missing '{field}'")


@pytest.mark.parametrize(
    "case_id",
    [
        "",
        "  ",
        None,
        123,
    ],
)
def test_rejects_invalid_test_result_id(case_id):
    report = build_report("first-model")
    report["test_results"][0]["test_id"] = case_id

    assert_report_rejected(report, "test_id")


def test_rejects_duplicate_test_results():
    report = build_report("first-model")
    report["test_results"][1]["test_id"] = report["test_results"][0]["test_id"]

    assert_report_rejected(report, "Duplicate test result")


@pytest.mark.parametrize(
    "passed",
    [
        1,
        0,
        "true",
        None,
    ],
)
def test_rejects_non_boolean_test_result_passed(passed):
    report = build_report("first-model")
    report["test_results"][0]["passed"] = passed

    assert_report_rejected(report, "passed must be boolean")


def test_rejects_passed_count_mismatch():
    report = build_report("first-model")
    report["test_results"][0]["passed"] = False

    assert_report_rejected(report, "passed count does not match")


def test_rejects_missing_response_count_mismatch():
    report = build_report("first-model")
    report["test_results"][0]["actual"] = None

    assert_report_rejected(report, "missing_responses does not match")


def test_rejects_inconsistent_provider_error_metadata():
    report = build_report(
        "first-model",
        provider_error_ids={"DNA001"},
    )
    report["test_results"][0]["actual"] = "OtherError"

    assert_report_rejected(report, "Provider error metadata")


def test_rejects_provider_errors_exceeding_failed_cases():
    report = build_report(
        "first-model",
        provider_error_ids={"DNA001"},
    )
    report["summary"]["failed"] = 0
    report["summary"]["passed"] = report["summary"]["total_tests"]
    report["test_results"][0]["passed"] = True
    report["summary"]["score_percentage"] = 100.0

    assert_report_rejected(report, "Provider errors exceed")


@pytest.mark.parametrize(
    "usage_totals",
    [
        None,
        [],
    ],
)
def test_rejects_invalid_usage_totals_container(usage_totals):
    report = build_report("first-model")
    report["execution"]["usage_totals"] = usage_totals

    assert_report_rejected(report, "usage_totals must be a dictionary")


@pytest.mark.parametrize(
    ("metric", "value", "message"),
    [
        ("", 10, "metric names"),
        ("prompt_eval_count", True, "nonnegative integer"),
        ("eval_count", -1, "nonnegative integer"),
        ("eval_count", "50", "nonnegative integer"),
    ],
)
def test_rejects_invalid_usage_metrics(metric, value, message):
    report = build_report("first-model")
    report["execution"]["usage_totals"] = {metric: value}

    assert_report_rejected(report, message)


def test_rejects_different_dataset_names():
    first = build_report("first-model")
    second = build_report("second-model")
    second["evaluation_metadata"]["dataset_name"] = "Other Dataset"

    with pytest.raises(ValueError, match="dataset name"):
        compare_ai_model_reports([first, second])


def test_rejects_different_dataset_versions():
    first = build_report("first-model")
    second = build_report("second-model")
    second["evaluation_metadata"]["dataset_version"] = "4.0"

    with pytest.raises(ValueError, match="dataset version"):
        compare_ai_model_reports([first, second])


def test_rejects_different_prompt_versions():
    first = build_report("first-model")
    second = build_report(
        "second-model",
        prompt_version="gc-content-v3",
    )

    with pytest.raises(ValueError, match="prompt version"):
        compare_ai_model_reports([first, second])


def test_rejects_incompatible_benchmark_case_signatures():
    first = build_report("first-model")
    second = build_report("second-model")
    second["test_results"][0]["expected"] = "Different expected value"

    with pytest.raises(ValueError, match="incompatible benchmark test cases"):
        compare_ai_model_reports([first, second])


def test_does_not_modify_original_reports():
    first = build_report("first-model")
    second = build_report("second-model")

    original_first = copy.deepcopy(first)
    original_second = copy.deepcopy(second)

    compare_ai_model_reports([first, second])

    assert first == original_first
    assert second == original_second
