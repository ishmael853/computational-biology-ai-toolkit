import json
from unittest.mock import patch

import pytest

from bio_toolkit.ollama_benchmark_runner import (
    DEFAULT_PROMPT_VERSION,
    build_gc_prompt,
    parse_ollama_answer,
    run_ollama_benchmark,
)
from bio_toolkit.ollama_provider import (
    OllamaProviderError,
)


def test_build_gc_prompt_contains_sequence_and_scientific_rules():
    case = {
        "id": "DNA001",
        "sequence": "ATGC",
        "expected": 50.0,
    }

    prompt = build_gc_prompt(case)

    assert "ATGC" in prompt
    assert "GC content percentage" in prompt
    assert "ValueError" in prompt
    assert "R=0.5" in prompt
    assert "50.0" not in prompt


@pytest.mark.parametrize(
    "sequence",
    [
        "",
        "ATGC",
        "  atgc  ",
        "ATGX",
    ],
)
def test_build_gc_prompt_accepts_string_sequences(sequence):
    prompt = build_gc_prompt({"sequence": sequence})

    assert isinstance(prompt, str)
    assert prompt


@pytest.mark.parametrize(
    "sequence",
    [
        None,
        123,
        [],
        {},
    ],
)
def test_build_gc_prompt_rejects_non_string_sequences(sequence):
    with pytest.raises(
        ValueError,
        match="sequence must be a string",
    ):
        build_gc_prompt({"sequence": sequence})


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"answer": 50.0}', {"answer": 50.0}),
        ('{"answer": 0}', {"answer": 0}),
        ('{"answer": -1.5}', {"answer": -1.5}),
        (
            '{"error_type": "ValueError"}',
            {"error_type": "ValueError"},
        ),
        (
            '{"error_type": "InvalidModelResponse"}',
            {"error_type": "InvalidModelResponse"},
        ),
    ],
)
def test_parse_ollama_answer_accepts_valid_responses(
    content,
    expected,
):
    assert parse_ollama_answer(content) == expected


@pytest.mark.parametrize(
    "content",
    [
        "not-json",
        "[]",
        '"50"',
        '{"answer": true}',
        '{"answer": "50"}',
        '{"answer": NaN}',
        '{"error_type": ""}',
        '{"error_type": 123}',
        '{"answer": 50, "error_type": "ValueError"}',
        '{"unexpected": 50}',
        "{}",
    ],
)
def test_parse_ollama_answer_rejects_invalid_responses(content):
    assert parse_ollama_answer(content) == {"error_type": "InvalidModelResponse"}


def sample_dataset():
    return {
        "test_cases": [
            {
                "id": "DNA001",
                "name": "Balanced sequence",
                "description": "Calculate GC content.",
                "category": "basic",
                "difficulty": "beginner",
                "sequence": "ATGC",
                "expected": 50.0,
            },
            {
                "id": "DNA008",
                "name": "Invalid sequence",
                "description": "Reject unsupported characters.",
                "category": "validation",
                "difficulty": "beginner",
                "sequence": "ATGX",
                "expected_exception": "ValueError",
            },
        ]
    }


@patch("bio_toolkit.ollama_benchmark_runner.evaluate_model_responses")
@patch("bio_toolkit.ollama_benchmark_runner.generate_ollama_response")
@patch("bio_toolkit.ollama_benchmark_runner.load_evaluation_dataset")
def test_run_ollama_benchmark_success(
    mock_load_dataset,
    mock_generate,
    mock_evaluate,
    tmp_path,
    caplog,
):
    mock_load_dataset.return_value = sample_dataset()

    mock_generate.side_effect = [
        {"message": {"content": '{"answer": 50.0}'}},
        {"message": {"content": '{"error_type": "ValueError"}'}},
    ]

    expected_report = {
        "summary": {
            "total_cases": 2,
            "passed": 2,
        }
    }
    mock_evaluate.return_value = expected_report

    output_path = tmp_path / "reports" / "ollama_report.json"

    with caplog.at_level("INFO", logger="bio_toolkit.ollama_benchmark_runner"):
        report = run_ollama_benchmark(
            model_name="qwen2.5:1.5b",
            output_path=output_path,
        )

    assert report["summary"]["total_cases"] == 2
    assert report["execution"]["provider"] == "Ollama"
    assert report["execution"]["model_name"] == "qwen2.5:1.5b"
    assert report["execution"]["prompt_version"] == DEFAULT_PROMPT_VERSION
    assert report["execution"]["cases_submitted"] == 2
    assert output_path.exists()
    assert "Starting Ollama benchmark" in caplog.text
    assert "Loaded 2 benchmark evaluation cases" in caplog.text
    assert "Ollama benchmark evaluation completed" in caplog.text

    saved_report = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved_report == report

    evaluator_responses = mock_evaluate.call_args.kwargs["responses"]

    assert evaluator_responses == [
        {"case_id": "DNA001", "answer": 50.0},
        {"case_id": "DNA008", "error_type": "ValueError"},
    ]


@patch("bio_toolkit.ollama_benchmark_runner.evaluate_model_responses")
@patch("bio_toolkit.ollama_benchmark_runner.generate_ollama_response")
@patch("bio_toolkit.ollama_benchmark_runner.load_evaluation_dataset")
def test_run_ollama_benchmark_records_provider_failure(
    mock_load_dataset,
    mock_generate,
    mock_evaluate,
):
    mock_load_dataset.return_value = {"test_cases": [sample_dataset()["test_cases"][0]]}

    mock_generate.side_effect = OllamaProviderError("Ollama is unavailable.")

    mock_evaluate.return_value = {"summary": {}}

    run_ollama_benchmark()

    evaluator_responses = mock_evaluate.call_args.kwargs["responses"]

    assert evaluator_responses == [
        {
            "case_id": "DNA001",
            "error_type": "ProviderError",
        }
    ]


@patch("bio_toolkit.ollama_benchmark_runner.evaluate_model_responses")
@patch("bio_toolkit.ollama_benchmark_runner.generate_ollama_response")
@patch("bio_toolkit.ollama_benchmark_runner.load_evaluation_dataset")
def test_run_ollama_benchmark_records_invalid_model_response(
    mock_load_dataset,
    mock_generate,
    mock_evaluate,
):
    mock_load_dataset.return_value = {"test_cases": [sample_dataset()["test_cases"][0]]}

    mock_generate.return_value = {"message": {"content": "This is not JSON."}}

    mock_evaluate.return_value = {"summary": {}}

    run_ollama_benchmark()

    evaluator_responses = mock_evaluate.call_args.kwargs["responses"]

    assert evaluator_responses == [
        {
            "case_id": "DNA001",
            "error_type": "InvalidModelResponse",
        }
    ]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"model_name": ""}, "model_name"),
        ({"base_url": ""}, "base_url"),
        ({"timeout": 0}, "timeout"),
        ({"timeout": -1}, "timeout"),
        ({"timeout": True}, "timeout"),
        ({"timeout": 1.5}, "timeout"),
    ],
)
def test_run_ollama_benchmark_rejects_invalid_configuration(
    kwargs,
    message,
):
    with pytest.raises(ValueError, match=message):
        run_ollama_benchmark(**kwargs)
