import json

import pytest

from src.bio_toolkit.benchmark_dataset import load_evaluation_dataset
from src.bio_toolkit.external_benchmark_runner import (
    load_model_submission,
    run_external_benchmark,
)

VALID_METADATA = {
    "provider": "Example Provider",
    "model_name": "Example Scientific Model",
    "model_version": "1.0",
    "prompt_version": "1.0",
}


def valid_responses():
    """Create correct responses for the scientific benchmark."""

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


def write_submission(tmp_path, submission):
    """Write a temporary JSON submission."""

    path = tmp_path / "model_submission.json"

    path.write_text(
        json.dumps(submission),
        encoding="utf-8",
    )

    return path


def valid_submission():
    return {
        "model_metadata": VALID_METADATA.copy(),
        "responses": valid_responses(),
    }


def test_load_valid_model_submission(tmp_path):
    path = write_submission(tmp_path, valid_submission())

    submission = load_model_submission(path)

    assert submission["model_metadata"]["provider"] == "Example Provider"
    assert len(submission["responses"]) == 15


def test_load_submission_rejects_invalid_path_type():
    with pytest.raises(TypeError, match="submission_path"):
        load_model_submission("submission.json")


def test_load_submission_rejects_missing_file(tmp_path):
    path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError, match="not found"):
        load_model_submission(path)


def test_load_submission_rejects_directory(tmp_path):
    with pytest.raises(ValueError, match="file"):
        load_model_submission(tmp_path)


def test_load_submission_rejects_invalid_json(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_model_submission(path)


@pytest.mark.parametrize(
    "content",
    [
        [],
        "invalid",
        123,
        None,
    ],
)
def test_load_submission_rejects_non_object_json(tmp_path, content):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(content), encoding="utf-8")

    with pytest.raises(ValueError, match="JSON object"):
        load_model_submission(path)


@pytest.mark.parametrize(
    "submission",
    [
        {},
        {"model_metadata": VALID_METADATA},
        {"responses": []},
    ],
)
def test_load_submission_rejects_missing_fields(tmp_path, submission):
    path = write_submission(tmp_path, submission)

    with pytest.raises(ValueError, match="missing required fields"):
        load_model_submission(path)


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        [],
        "invalid",
    ],
)
def test_load_submission_rejects_invalid_metadata_structure(
    tmp_path,
    metadata,
):
    submission = valid_submission()
    submission["model_metadata"] = metadata
    path = write_submission(tmp_path, submission)

    with pytest.raises(ValueError, match="model_metadata"):
        load_model_submission(path)


@pytest.mark.parametrize(
    "responses",
    [
        None,
        {},
        "invalid",
        123,
    ],
)
def test_load_submission_rejects_invalid_responses_structure(
    tmp_path,
    responses,
):
    submission = valid_submission()
    submission["responses"] = responses
    path = write_submission(tmp_path, submission)

    with pytest.raises(ValueError, match="responses"):
        load_model_submission(path)


def test_runner_evaluates_all_correct_responses(tmp_path):
    submission_path = write_submission(
        tmp_path,
        valid_submission(),
    )

    report = run_external_benchmark(submission_path)

    assert report["summary"]["total_tests"] == 15
    assert report["summary"]["passed"] == 15
    assert report["summary"]["score_percentage"] == 100.0
    assert report["evaluation_metadata"]["submission_file"] == "model_submission.json"


def test_runner_detects_incorrect_model_responses(tmp_path):
    submission = valid_submission()
    submission["responses"][0]["answer"] = 25.0

    submission_path = write_submission(tmp_path, submission)

    report = run_external_benchmark(submission_path)

    assert report["summary"]["passed"] == 14
    assert report["summary"]["failed"] == 1


def test_runner_saves_evaluation_report(tmp_path):
    submission_path = write_submission(
        tmp_path,
        valid_submission(),
    )

    output_path = tmp_path / "reports" / "evaluation.json"

    report = run_external_benchmark(
        submission_path,
        output_path,
    )

    assert output_path.exists()

    saved_report = json.loads(output_path.read_text(encoding="utf-8"))

    assert saved_report["summary"] == report["summary"]
    assert saved_report["evaluation_metadata"]["provider"] == ("Example Provider")


def test_runner_creates_missing_output_directories(tmp_path):
    submission_path = write_submission(
        tmp_path,
        valid_submission(),
    )

    output_path = tmp_path / "new_directory" / "nested_directory" / "report.json"

    run_external_benchmark(
        submission_path,
        output_path,
    )

    assert output_path.exists()


def test_runner_rejects_invalid_output_path_type(tmp_path):
    submission_path = write_submission(
        tmp_path,
        valid_submission(),
    )

    with pytest.raises(TypeError, match="output_path"):
        run_external_benchmark(
            submission_path,
            "report.json",
        )


def test_runner_accepts_no_output_path(tmp_path):
    submission_path = write_submission(
        tmp_path,
        valid_submission(),
    )

    report = run_external_benchmark(submission_path)

    assert report["summary"]["score_percentage"] == 100.0


def test_runner_does_not_modify_original_submission(tmp_path):
    submission = valid_submission()
    submission_path = write_submission(tmp_path, submission)

    original_content = submission_path.read_text(encoding="utf-8")

    run_external_benchmark(submission_path)

    updated_content = submission_path.read_text(encoding="utf-8")

    assert updated_content == original_content
