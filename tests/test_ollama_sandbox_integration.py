import json
from unittest.mock import Mock

import pytest

from src.bio_toolkit.ollama_provider import OllamaProviderError
from src.bio_toolkit.ollama_sandbox_integration import (
    GC_CONTENT_GENERATION_PROMPT,
    parse_generated_python_code,
    run_ollama_sandbox_evaluation,
)
from src.bio_toolkit.scientific_validator import ScientificValidationError

VALID_SOURCE = """
def calculate_gc_content(sequence):
    return 50.0
"""


def make_provider_response(source_code: str) -> dict:
    """Create a simulated Ollama JSON response."""

    return {"message": {"content": json.dumps({"code": source_code})}}


@pytest.fixture
def mock_validation_report():
    """Create a representative scientific validation report."""

    from src.bio_toolkit.scientific_validator import (
        ScientificTestResult,
        ScientificValidationReport,
    )

    results = (
        ScientificTestResult(
            test_id="DNA001",
            test_name="balanced_dna",
            category="typical_input",
            difficulty="beginner",
            passed=True,
            expected=50.0,
            actual=50.0,
            error=None,
        ),
    )

    return ScientificValidationReport(
        candidate_name="Ollama Scientific Code Candidate",
        total_tests=1,
        passed=1,
        failed=0,
        score_percentage=100.0,
        execution_timed_out=False,
        output_truncated=False,
        execution_duration_seconds=0.5,
        test_results=results,
    )


def test_parse_valid_generated_code():
    result = parse_generated_python_code(json.dumps({"code": VALID_SOURCE}))

    assert result == VALID_SOURCE


def test_parse_rejects_invalid_json():
    with pytest.raises(ValueError, match="invalid JSON"):
        parse_generated_python_code("not json")


def test_parse_rejects_non_object_response():
    with pytest.raises(ValueError, match="exactly one"):
        parse_generated_python_code(json.dumps(["code"]))


def test_parse_rejects_additional_json_fields():
    content = json.dumps(
        {
            "code": VALID_SOURCE,
            "explanation": "Some explanation",
        }
    )

    with pytest.raises(ValueError, match="exactly one"):
        parse_generated_python_code(content)


@pytest.mark.parametrize("source", ["", "   ", None, 123])
def test_parse_rejects_empty_or_non_string_code(source):
    with pytest.raises(ValueError, match="non-empty string"):
        parse_generated_python_code(json.dumps({"code": source}))


def test_parse_rejects_invalid_python_syntax():
    content = json.dumps({"code": "def calculate_gc_content("})

    with pytest.raises(ValueError, match="invalid Python syntax"):
        parse_generated_python_code(content)


def test_parse_rejects_missing_required_function():
    content = json.dumps({"code": "def another_function():\n    return 1"})

    with pytest.raises(ValueError, match="exactly one"):
        parse_generated_python_code(content)


def test_parse_rejects_duplicate_required_functions():
    source = (
        "def calculate_gc_content(sequence):\n"
        "    return 50\n\n"
        "def calculate_gc_content(sequence):\n"
        "    return 60\n"
    )

    with pytest.raises(ValueError, match="exactly one"):
        parse_generated_python_code(json.dumps({"code": source}))


def test_parse_rejects_asynchronous_required_function():
    source = "async def calculate_gc_content(sequence):\n    return 50"

    with pytest.raises(ValueError, match="synchronous"):
        parse_generated_python_code(json.dumps({"code": source}))


def test_parse_rejects_oversized_source():
    source = "def calculate_gc_content(sequence):\n    return 50\n" + "#" * 65536

    with pytest.raises(ValueError, match="exceeds"):
        parse_generated_python_code(json.dumps({"code": source}))


def test_successful_ollama_sandbox_evaluation(
    monkeypatch,
    mock_validation_report,
):
    from src.bio_toolkit import ollama_sandbox_integration as integration

    provider_mock = Mock(return_value=make_provider_response(VALID_SOURCE))
    validator_mock = Mock(return_value=mock_validation_report)

    monkeypatch.setattr(
        integration,
        "generate_ollama_response",
        provider_mock,
    )
    monkeypatch.setattr(
        integration,
        "validate_scientific_code",
        validator_mock,
    )

    report = run_ollama_sandbox_evaluation()

    assert report.success is True
    assert report.total_tests == 1
    assert report.passed_tests == 1
    assert report.score_percentage == 100.0

    provider_mock.assert_called_once()
    validator_mock.assert_called_once()

    assert validator_mock.call_args.kwargs["candidate_source"] == VALID_SOURCE


def test_provider_failure_creates_execution_report(monkeypatch):
    from src.bio_toolkit import ollama_sandbox_integration as integration
    from src.bio_toolkit.execution_reporting import ExecutionErrorCategory

    provider_mock = Mock(side_effect=OllamaProviderError("Ollama is unavailable"))
    validator_mock = Mock()

    monkeypatch.setattr(
        integration,
        "generate_ollama_response",
        provider_mock,
    )
    monkeypatch.setattr(
        integration,
        "validate_scientific_code",
        validator_mock,
    )

    report = run_ollama_sandbox_evaluation()

    assert report.success is False
    assert report.total_tests == 0
    assert report.failed_tests == 0
    assert report.error_summary[0].category == ExecutionErrorCategory.RUNTIME_ERROR

    validator_mock.assert_not_called()


def test_invalid_model_response_does_not_start_validation(monkeypatch):
    from src.bio_toolkit import ollama_sandbox_integration as integration

    provider_mock = Mock(return_value={"message": {"content": "invalid JSON"}})
    validator_mock = Mock()

    monkeypatch.setattr(
        integration,
        "generate_ollama_response",
        provider_mock,
    )
    monkeypatch.setattr(
        integration,
        "validate_scientific_code",
        validator_mock,
    )

    report = run_ollama_sandbox_evaluation()

    assert report.success is False
    assert report.execution_metadata["docker_validation_started"] is False

    validator_mock.assert_not_called()


def test_scientific_validation_failure_creates_report(monkeypatch):
    from src.bio_toolkit import ollama_sandbox_integration as integration
    from src.bio_toolkit.execution_reporting import ExecutionErrorCategory

    provider_mock = Mock(return_value=make_provider_response(VALID_SOURCE))
    validator_mock = Mock(
        side_effect=ScientificValidationError("Sandbox validation failed")
    )

    monkeypatch.setattr(
        integration,
        "generate_ollama_response",
        provider_mock,
    )
    monkeypatch.setattr(
        integration,
        "validate_scientific_code",
        validator_mock,
    )

    report = run_ollama_sandbox_evaluation()

    assert report.success is False
    assert report.error_summary[0].category == (
        ExecutionErrorCategory.SCIENTIFIC_VALIDATION_ERROR
    )
    assert report.execution_metadata["docker_validation_started"] is True


def test_execution_report_is_saved(monkeypatch, mock_validation_report, tmp_path):
    from src.bio_toolkit import ollama_sandbox_integration as integration

    monkeypatch.setattr(
        integration,
        "generate_ollama_response",
        Mock(return_value=make_provider_response(VALID_SOURCE)),
    )
    monkeypatch.setattr(
        integration,
        "validate_scientific_code",
        Mock(return_value=mock_validation_report),
    )

    save_mock = Mock()
    monkeypatch.setattr(
        integration,
        "save_execution_report",
        save_mock,
    )

    output_path = tmp_path / "reports" / "ollama_report.json"

    report = run_ollama_sandbox_evaluation(output_path=output_path)

    save_mock.assert_called_once_with(report, output_path)


def test_generation_prompt_does_not_contain_benchmark_answers():
    assert "calculate_gc_content" in GC_CONTENT_GENERATION_PROMPT
    assert "DNA001" not in GC_CONTENT_GENERATION_PROMPT
    assert "50.0" not in GC_CONTENT_GENERATION_PROMPT
