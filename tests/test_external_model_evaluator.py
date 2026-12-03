import pytest

from src.bio_toolkit.benchmark_dataset import load_evaluation_dataset
from src.bio_toolkit.external_model_evaluator import (
    evaluate_model_responses,
)

VALID_METADATA = {
    "provider": "Example Provider",
    "model_name": "Example Scientific Model",
    "model_version": "1.0",
    "prompt_version": "1.0",
}


def valid_responses():
    """Build correct structured responses for all benchmark cases."""
    dataset = load_evaluation_dataset()
    responses = []

    for case in dataset["test_cases"]:
        if "expected_exception" in case:
            responses.append(
                {
                    "case_id": case["id"],
                    "error_type": case["expected_exception"],
                }
            )
        else:
            responses.append(
                {
                    "case_id": case["id"],
                    "answer": case["expected"],
                }
            )

    return responses


def test_external_model_passes_all_benchmark_cases():
    report = evaluate_model_responses(
        VALID_METADATA,
        valid_responses(),
    )

    assert report["summary"]["total_tests"] == 15
    assert report["summary"]["passed"] == 15
    assert report["summary"]["failed"] == 0
    assert report["summary"]["score_percentage"] == 100.0
    assert report["summary"]["missing_responses"] == 0


def test_report_contains_model_metadata():
    report = evaluate_model_responses(
        VALID_METADATA,
        valid_responses(),
    )

    metadata = report["evaluation_metadata"]

    assert metadata["provider"] == "Example Provider"
    assert metadata["model_name"] == "Example Scientific Model"
    assert metadata["model_version"] == "1.0"
    assert metadata["prompt_version"] == "1.0"
    assert metadata["dataset_version"] == "3.0"
    assert metadata["total_test_cases"] == 15


def test_report_contains_individual_test_results():
    report = evaluate_model_responses(
        VALID_METADATA,
        valid_responses(),
    )

    assert len(report["test_results"]) == 15

    for result in report["test_results"]:
        assert "test_id" in result
        assert "test_name" in result
        assert "category" in result
        assert "difficulty" in result
        assert "passed" in result
        assert "expected" in result
        assert "actual" in result
        assert "error" in result


def test_evaluator_detects_incorrect_numerical_answer():
    responses = valid_responses()
    responses[0]["answer"] = 75.0

    report = evaluate_model_responses(VALID_METADATA, responses)

    assert report["summary"]["failed"] == 1
    assert report["summary"]["score_percentage"] < 100.0
    assert report["test_results"][0]["passed"] is False


def test_evaluator_accepts_numerically_equivalent_answer():
    responses = valid_responses()
    responses[0]["answer"] = 50

    report = evaluate_model_responses(VALID_METADATA, responses)

    assert report["test_results"][0]["passed"] is True


def test_evaluator_detects_wrong_exception_type():
    responses = valid_responses()
    responses[7]["error_type"] = "TypeError"

    report = evaluate_model_responses(VALID_METADATA, responses)

    assert report["test_results"][7]["passed"] is False
    assert report["test_results"][7]["actual"] == "TypeError"


def test_evaluator_rejects_answer_when_exception_is_expected():
    responses = valid_responses()
    responses[7] = {
        "case_id": "DNA008",
        "answer": 50.0,
    }

    report = evaluate_model_responses(VALID_METADATA, responses)

    assert report["test_results"][7]["passed"] is False


def test_evaluator_rejects_exception_when_number_is_expected():
    responses = valid_responses()
    responses[0] = {
        "case_id": "DNA001",
        "error_type": "ValueError",
    }

    report = evaluate_model_responses(VALID_METADATA, responses)

    assert report["test_results"][0]["passed"] is False


def test_evaluator_handles_missing_responses():
    responses = valid_responses()[:-2]

    report = evaluate_model_responses(VALID_METADATA, responses)

    assert report["summary"]["missing_responses"] == 2
    assert report["summary"]["failed"] == 2
    assert report["test_results"][-1]["error"] == "No response provided."


def test_evaluator_returns_category_scores():
    report = evaluate_model_responses(
        VALID_METADATA,
        valid_responses(),
    )

    assert report["category_scores"]["typical_input"]["score_percentage"] == 100.0
    assert report["category_scores"]["ambiguity_support"]["score_percentage"] == 100.0
    assert report["category_scores"]["input_validation"]["score_percentage"] == 100.0


def test_evaluator_returns_difficulty_scores():
    report = evaluate_model_responses(
        VALID_METADATA,
        valid_responses(),
    )

    assert set(report["difficulty_scores"]) == {
        "beginner",
        "intermediate",
        "advanced",
    }

    for score in report["difficulty_scores"].values():
        assert score["score_percentage"] == 100.0


def test_evaluator_rejects_non_dictionary_metadata():
    with pytest.raises(TypeError, match="model_metadata"):
        evaluate_model_responses([], valid_responses())


@pytest.mark.parametrize(
    "field",
    ["provider", "model_name", "prompt_version"],
)
def test_evaluator_rejects_missing_metadata(field):
    metadata = VALID_METADATA.copy()
    del metadata[field]

    with pytest.raises(ValueError, match="missing fields"):
        evaluate_model_responses(metadata, valid_responses())


@pytest.mark.parametrize(
    "value",
    [None, "", "   ", 123],
)
def test_evaluator_rejects_invalid_required_metadata(value):
    metadata = VALID_METADATA.copy()
    metadata["provider"] = value

    with pytest.raises(ValueError, match="provider"):
        evaluate_model_responses(metadata, valid_responses())


@pytest.mark.parametrize(
    "value",
    ["", "   ", 123],
)
def test_evaluator_rejects_invalid_optional_model_version(value):
    metadata = VALID_METADATA.copy()
    metadata["model_version"] = value

    with pytest.raises(ValueError, match="model_version"):
        evaluate_model_responses(metadata, valid_responses())


def test_evaluator_accepts_missing_optional_model_version():
    metadata = VALID_METADATA.copy()
    del metadata["model_version"]

    report = evaluate_model_responses(metadata, valid_responses())

    assert report["evaluation_metadata"]["model_version"] is None


def test_evaluator_rejects_non_list_responses():
    with pytest.raises(TypeError, match="responses"):
        evaluate_model_responses(VALID_METADATA, "invalid")


def test_evaluator_rejects_non_dictionary_response():
    with pytest.raises(TypeError, match="must be a dictionary"):
        evaluate_model_responses(VALID_METADATA, ["invalid"])


def test_evaluator_rejects_missing_case_id():
    with pytest.raises(ValueError, match="case_id"):
        evaluate_model_responses(
            VALID_METADATA,
            [{"answer": 50.0}],
        )


def test_evaluator_rejects_unknown_case_id():
    with pytest.raises(ValueError, match="Unknown benchmark case ID"):
        evaluate_model_responses(
            VALID_METADATA,
            [{"case_id": "UNKNOWN", "answer": 50.0}],
        )


def test_evaluator_rejects_duplicate_responses():
    responses = valid_responses()
    responses.append(responses[0].copy())

    with pytest.raises(ValueError, match="Duplicate response"):
        evaluate_model_responses(VALID_METADATA, responses)


@pytest.mark.parametrize(
    "response",
    [
        {"case_id": "DNA001"},
        {"case_id": "DNA001", "answer": 50.0, "error_type": "ValueError"},
    ],
)
def test_evaluator_requires_exactly_one_response_outcome(response):
    with pytest.raises(ValueError, match="exactly one"):
        evaluate_model_responses(VALID_METADATA, [response])


@pytest.mark.parametrize(
    "answer",
    [True, False, "50", None, float("nan"), float("inf"), float("-inf")],
)
def test_evaluator_rejects_invalid_numerical_answers(answer):
    with pytest.raises(ValueError, match="finite numeric"):
        evaluate_model_responses(
            VALID_METADATA,
            [{"case_id": "DNA001", "answer": answer}],
        )


@pytest.mark.parametrize(
    "error_type",
    ["", "   ", 123, None],
)
def test_evaluator_rejects_invalid_error_types(error_type):
    with pytest.raises(ValueError, match="error_type"):
        evaluate_model_responses(
            VALID_METADATA,
            [{"case_id": "DNA008", "error_type": error_type}],
        )


def test_evaluator_does_not_execute_generated_code():
    response = {
        "case_id": "DNA001",
        "answer": 50.0,
        "generated_code": "raise RuntimeError('Must not execute')",
    }

    report = evaluate_model_responses(
        VALID_METADATA,
        [response],
    )

    assert report["test_results"][0]["passed"] is True
    assert "does not execute" in report["evaluation_notice"]
