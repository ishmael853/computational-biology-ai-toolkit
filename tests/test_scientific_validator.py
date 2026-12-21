"""Tests for sandbox-based scientific code validation."""

import json
import os
import subprocess
import sys

import pytest

import bio_toolkit.scientific_validator as validator
from bio_toolkit.sandbox_executor import DockerExecutionResult


@pytest.fixture
def sample_case():
    return {
        "id": "DNA001",
        "name": "Basic DNA sequence",
        "category": "sequence_analysis",
        "difficulty": "beginner",
        "sequence": "ATGC",
        "expected": 50.0,
    }


@pytest.fixture
def execution_result():
    return DockerExecutionResult(
        stdout="",
        stderr="",
        returncode=0,
        timed_out=False,
        duration_seconds=0.25,
        output_truncated=False,
    )


def make_execution(stdout="", **overrides):
    values = {
        "stdout": stdout,
        "stderr": "",
        "returncode": 0,
        "timed_out": False,
        "duration_seconds": 0.25,
        "output_truncated": False,
    }
    values.update(overrides)
    return DockerExecutionResult(**values)


def test_validate_tolerance_accepts_valid_values():
    validator._validate_tolerance(0.001, "tolerance")
    validator._validate_tolerance(0, "tolerance")
    validator._validate_tolerance(1, "tolerance")


@pytest.mark.parametrize("value", [True, False, "0.1", None])
def test_validate_tolerance_rejects_invalid_types(value):
    with pytest.raises(TypeError):
        validator._validate_tolerance(value, "tolerance")


@pytest.mark.parametrize("value", [-1, float("inf"), float("-inf"), float("nan")])
def test_validate_tolerance_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        validator._validate_tolerance(value, "tolerance")


def test_build_validation_program_contains_candidate_and_test_case(sample_case):
    source = "def calculate_gc_content(sequence): return 50"

    program = validator._build_validation_program(
        source,
        [sample_case],
    )

    assert isinstance(program, str)
    assert "WORKER_SOURCE" in program
    assert "test_cases" in program
    assert "calculate_gc_content" in program
    assert "subprocess.Popen(" in program
    assert "[sys.executable, '-I', '-c', WORKER_SOURCE]" in program
    assert "shell=False" in program
    assert "WORKER_TIMEOUT = 2.0" in program
    assert "MAX_OUTPUT = 64 * 1024" in program
    assert "worker.wait(timeout=WORKER_TIMEOUT)" in program
    assert "capture_output=True" not in program


def test_generated_supervisor_terminates_infinite_candidate(sample_case):
    import time

    program = validator._build_validation_program(
        "def calculate_gc_content(sequence):\n    while True:\n        pass",
        [sample_case],
    )

    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-I", "-c", program],
        capture_output=True,
        text=True,
        timeout=8,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    outcome = json.loads(result.stdout)["results"][0]["outcome"]
    assert outcome["kind"] == "worker_error"
    assert "time limit" in outcome["message"]
    assert time.monotonic() - started < 8


def test_generated_supervisor_rejects_excessive_output(sample_case):
    program = validator._build_validation_program(
        "import os\n"
        "def calculate_gc_content(sequence):\n"
        "    os.write(1, b'x' * (1024 * 1024))\n"
        "    return 50.0",
        [sample_case],
    )

    result = subprocess.run(
        [sys.executable, "-I", "-c", program],
        capture_output=True,
        text=True,
        timeout=8,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    outcome = json.loads(result.stdout)["results"][0]["outcome"]
    assert outcome["kind"] == "worker_error"
    assert "output exceeded" in outcome["message"]


def test_worker_caps_candidate_print_output():
    payload = {
        "source": (
            "def calculate_gc_content(sequence):\n"
            "    print('X' * 1000000)\n"
            "    print('Y' * 1000000, file=__import__('sys').stderr)\n"
            "    return 50.0"
        ),
        "sequence": "ATGC",
    }

    result = subprocess.run(
        [sys.executable, "-I", "-c", validator._WORKER_SOURCE],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )

    assert result.returncode == 0
    assert json.loads(result.stdout)["kind"] == "return"
    assert result.stderr == ""


def test_evaluate_outcome_accepts_correct_numeric_result(sample_case):
    result = validator._evaluate_outcome(
        sample_case,
        {"kind": "return", "actual": 50.0},
        1e-9,
        1e-9,
    )

    assert result.passed is True
    assert result.actual == 50.0
    assert result.error is None


def test_evaluate_outcome_accepts_value_within_tolerance(sample_case):
    result = validator._evaluate_outcome(
        sample_case,
        {"kind": "return", "actual": 50.000000001},
        1e-8,
        1e-8,
    )

    assert result.passed is True


def test_evaluate_outcome_rejects_incorrect_numeric_result(sample_case):
    result = validator._evaluate_outcome(
        sample_case,
        {"kind": "return", "actual": 40.0},
        1e-9,
        1e-9,
    )

    assert result.passed is False
    assert result.error == "Scientific result does not match the reference value."


@pytest.mark.parametrize(
    "actual",
    [True, None, "50", float("nan"), float("inf"), -1, 101],
)
def test_evaluate_outcome_rejects_invalid_numeric_results(sample_case, actual):
    result = validator._evaluate_outcome(
        sample_case,
        {"kind": "return", "actual": actual},
        1e-9,
        1e-9,
    )

    assert result.passed is False
    assert result.error is not None


def test_evaluate_outcome_rejects_invalid_reference_value(sample_case):
    sample_case["expected"] = None

    result = validator._evaluate_outcome(
        sample_case,
        {"kind": "return", "actual": 50.0},
        1e-9,
        1e-9,
    )

    assert result.passed is False


def test_evaluate_outcome_accepts_expected_exception():
    case = {
        "id": "DNA008",
        "name": "Invalid nucleotide",
        "category": "sequence_analysis",
        "difficulty": "beginner",
        "sequence": "ATGX",
        "expected_exception": "ValueError",
    }

    result = validator._evaluate_outcome(
        case,
        {
            "kind": "exception",
            "exception_type": "ValueError",
            "message": "Invalid nucleotide",
        },
        1e-9,
        1e-9,
    )

    assert result.passed is True
    assert result.actual == "ValueError"


def test_evaluate_outcome_rejects_unexpected_exception(sample_case):
    result = validator._evaluate_outcome(
        sample_case,
        {
            "kind": "exception",
            "exception_type": "TypeError",
            "message": "Unexpected error",
        },
        1e-9,
        1e-9,
    )

    assert result.passed is False
    assert "TypeError" in result.error


def test_evaluate_outcome_rejects_wrong_expected_exception():
    case = {
        "id": "DNA008",
        "name": "Invalid nucleotide",
        "category": "sequence_analysis",
        "difficulty": "beginner",
        "sequence": "ATGX",
        "expected_exception": "ValueError",
    }

    result = validator._evaluate_outcome(
        case,
        {
            "kind": "exception",
            "exception_type": "TypeError",
            "message": "Wrong exception",
        },
        1e-9,
        1e-9,
    )

    assert result.passed is False
    assert "Expected ValueError" in result.error


def test_evaluate_outcome_rejects_return_when_exception_expected():
    case = {
        "id": "DNA008",
        "name": "Invalid nucleotide",
        "category": "sequence_analysis",
        "difficulty": "beginner",
        "sequence": "ATGX",
        "expected_exception": "ValueError",
    }

    result = validator._evaluate_outcome(
        case,
        {"kind": "return", "actual": 50.0},
        1e-9,
        1e-9,
    )

    assert result.passed is False


def test_evaluate_outcome_handles_worker_error(sample_case):
    result = validator._evaluate_outcome(
        sample_case,
        {"kind": "worker_error", "message": "Worker crashed"},
        1e-9,
        1e-9,
    )

    assert result.passed is False
    assert result.error == "Worker crashed"


def test_evaluate_outcome_handles_unknown_outcome(sample_case):
    result = validator._evaluate_outcome(
        sample_case,
        {"kind": "unknown"},
        1e-9,
        1e-9,
    )

    assert result.passed is False
    assert result.error == "Candidate returned an unknown worker outcome."


def test_parse_execution_results_builds_report(sample_case, execution_result):
    payload = {
        "results": [
            {
                "test_id": "DNA001",
                "outcome": {"kind": "return", "actual": 50.0},
            }
        ]
    }

    execution = make_execution(stdout=json.dumps(payload))

    report = validator._parse_execution_results(
        execution,
        "Test Candidate",
        [sample_case],
        1e-9,
        1e-9,
    )

    assert report.candidate_name == "Test Candidate"
    assert report.total_tests == 1
    assert report.passed == 1
    assert report.failed == 0
    assert report.score_percentage == 100.0
    assert report.execution_duration_seconds == 0.25
    assert report.test_results[0].passed is True


def test_parse_execution_results_calculates_partial_score(sample_case):
    second_case = {
        **sample_case,
        "id": "DNA002",
        "name": "Second test",
        "sequence": "GGGCCC",
        "expected": 100.0,
    }

    payload = {
        "results": [
            {
                "test_id": "DNA001",
                "outcome": {"kind": "return", "actual": 50.0},
            },
            {
                "test_id": "DNA002",
                "outcome": {"kind": "return", "actual": 0.0},
            },
        ]
    }

    report = validator._parse_execution_results(
        make_execution(stdout=json.dumps(payload)),
        "Partial Candidate",
        [sample_case, second_case],
        1e-9,
        1e-9,
    )

    assert report.total_tests == 2
    assert report.passed == 1
    assert report.failed == 1
    assert report.score_percentage == 50.0


def test_parse_execution_results_rejects_timeout(sample_case):
    with pytest.raises(validator.ScientificValidationError):
        validator._parse_execution_results(
            make_execution(timed_out=True),
            "Candidate",
            [sample_case],
            1e-9,
            1e-9,
        )


def test_parse_execution_results_rejects_nonzero_exit(sample_case):
    with pytest.raises(validator.ScientificValidationError):
        validator._parse_execution_results(
            make_execution(returncode=1, stderr="Docker failure"),
            "Candidate",
            [sample_case],
            1e-9,
            1e-9,
        )


def test_parse_execution_results_rejects_truncated_output(sample_case):
    with pytest.raises(validator.ScientificValidationError):
        validator._parse_execution_results(
            make_execution(output_truncated=True),
            "Candidate",
            [sample_case],
            1e-9,
            1e-9,
        )


def test_parse_execution_results_rejects_invalid_json(sample_case):
    with pytest.raises(validator.ScientificValidationError):
        validator._parse_execution_results(
            make_execution(stdout="not json"),
            "Candidate",
            [sample_case],
            1e-9,
            1e-9,
        )


@pytest.mark.parametrize("payload", ["[]", "{}", '{"results": "invalid"}'])
def test_parse_execution_results_rejects_invalid_structure(
    sample_case,
    payload,
):
    with pytest.raises(validator.ScientificValidationError):
        validator._parse_execution_results(
            make_execution(stdout=payload),
            "Candidate",
            [sample_case],
            1e-9,
            1e-9,
        )


def test_parse_execution_results_rejects_wrong_result_count(sample_case):
    payload = {"results": []}

    with pytest.raises(validator.ScientificValidationError):
        validator._parse_execution_results(
            make_execution(stdout=json.dumps(payload)),
            "Candidate",
            [sample_case],
            1e-9,
            1e-9,
        )


def test_parse_execution_results_rejects_mismatched_test_id(sample_case):
    payload = {
        "results": [
            {
                "test_id": "WRONG_ID",
                "outcome": {"kind": "return", "actual": 50.0},
            }
        ]
    }

    with pytest.raises(validator.ScientificValidationError):
        validator._parse_execution_results(
            make_execution(stdout=json.dumps(payload)),
            "Candidate",
            [sample_case],
            1e-9,
            1e-9,
        )


def test_parse_execution_results_rejects_malformed_result(sample_case):
    payload = {
        "results": [
            {
                "test_id": "DNA001",
                "outcome": "invalid",
            }
        ]
    }

    with pytest.raises(validator.ScientificValidationError):
        validator._parse_execution_results(
            make_execution(stdout=json.dumps(payload)),
            "Candidate",
            [sample_case],
            1e-9,
            1e-9,
        )


def test_report_to_dict(sample_case):
    result = validator.ScientificTestResult(
        test_id="DNA001",
        test_name="Basic DNA sequence",
        category="sequence_analysis",
        difficulty="beginner",
        passed=True,
        expected=50.0,
        actual=50.0,
    )

    report = validator.ScientificValidationReport(
        candidate_name="Candidate",
        total_tests=1,
        passed=1,
        failed=0,
        score_percentage=100.0,
        execution_timed_out=False,
        output_truncated=False,
        execution_duration_seconds=0.25,
        test_results=(result,),
    )

    converted = report.to_dict()

    assert converted["candidate_name"] == "Candidate"
    assert converted["total_tests"] == 1
    assert converted["test_results"][0]["passed"] is True


def test_validate_scientific_code_rejects_non_string_source():
    with pytest.raises(TypeError):
        validator.validate_scientific_code(None)


@pytest.mark.parametrize("source", ["", "   ", "\n"])
def test_validate_scientific_code_rejects_empty_source(source):
    with pytest.raises(ValueError):
        validator.validate_scientific_code(source)


def test_validate_scientific_code_rejects_oversized_source():
    source = " " * (validator.MAX_CANDIDATE_SOURCE_BYTES + 1)

    with pytest.raises(ValueError):
        validator.validate_scientific_code(source)


@pytest.mark.parametrize("name", ["", " ", None, 123])
def test_validate_scientific_code_rejects_invalid_candidate_name(name):
    with pytest.raises(ValueError):
        validator.validate_scientific_code(
            "def calculate_gc_content(sequence): return 50",
            candidate_name=name,
        )


@pytest.mark.parametrize("timeout", [True, False, "10", None])
def test_validate_scientific_code_rejects_invalid_timeout_types(timeout):
    with pytest.raises(TypeError):
        validator.validate_scientific_code(
            "def calculate_gc_content(sequence): return 50",
            timeout_seconds=timeout,
        )


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_validate_scientific_code_rejects_invalid_timeout_values(timeout):
    with pytest.raises(ValueError):
        validator.validate_scientific_code(
            "def calculate_gc_content(sequence): return 50",
            timeout_seconds=timeout,
        )


def test_validate_scientific_code_rejects_invalid_tolerances():
    with pytest.raises(TypeError):
        validator.validate_scientific_code(
            "def calculate_gc_content(sequence): return 50",
            relative_tolerance=True,
        )

    with pytest.raises(ValueError):
        validator.validate_scientific_code(
            "def calculate_gc_content(sequence): return 50",
            absolute_tolerance=-1,
        )


def test_validate_scientific_code_runs_sandbox_and_returns_report(
    monkeypatch,
    sample_case,
    caplog,
):
    dataset = {"test_cases": [sample_case]}
    payload = {
        "results": [
            {
                "test_id": "DNA001",
                "outcome": {"kind": "return", "actual": 50.0},
            }
        ]
    }

    calls = {}

    def fake_execute(program, timeout_seconds):
        calls["program"] = program
        calls["timeout_seconds"] = timeout_seconds
        return make_execution(stdout=json.dumps(payload))

    monkeypatch.setattr(
        validator,
        "load_evaluation_dataset",
        lambda: dataset,
    )
    monkeypatch.setattr(
        validator,
        "execute_python_code",
        fake_execute,
    )

    report = validator.validate_scientific_code(
        "def calculate_gc_content(sequence): return 50",
        candidate_name="Mock Candidate",
        timeout_seconds=8,
    )
    with caplog.at_level("INFO", logger="bio_toolkit.scientific_validator"):
        report = validator.validate_scientific_code(
            "def calculate_gc_content(sequence): return 50",
            candidate_name="Mock Candidate",
            timeout_seconds=8,
        )

    assert "Starting scientific code validation" in caplog.text
    assert "Loaded 1 scientific validation test cases" in caplog.text
    assert "Scientific sandbox execution completed" in caplog.text
    assert "Scientific validation completed: 1/1 tests passed" in caplog.text

    assert report.passed == 1
    assert report.score_percentage == 100.0
    assert calls["timeout_seconds"] == 8
    assert "calculate_gc_content" in calls["program"]


def test_candidate_stdout_does_not_corrupt_validation_report(
    monkeypatch,
    sample_case,
):
    dataset = {"test_cases": [sample_case]}
    payload = {
        "results": [
            {
                "test_id": "DNA001",
                "outcome": {"kind": "return", "actual": 50.0},
            }
        ]
    }

    captured_program = {}

    def fake_execute(program, timeout_seconds):
        captured_program["program"] = program
        return make_execution(stdout=json.dumps(payload))

    monkeypatch.setattr(
        validator,
        "load_evaluation_dataset",
        lambda: dataset,
    )
    monkeypatch.setattr(
        validator,
        "execute_python_code",
        fake_execute,
    )

    report = validator.validate_scientific_code("""
def calculate_gc_content(sequence):
    print("Untrusted candidate output")
    return 50
""")

    assert report.passed == 1
    assert report.score_percentage == 100.0
    assert "redirect_stdout" in captured_program["program"]
    assert "redirect_stderr" in captured_program["program"]


def test_validate_scientific_code_propagates_sandbox_failure(
    monkeypatch,
    sample_case,
):
    monkeypatch.setattr(
        validator,
        "load_evaluation_dataset",
        lambda: {"test_cases": [sample_case]},
    )

    def fail_execution(*args, **kwargs):
        raise validator.ScientificValidationError("Docker unavailable")

    monkeypatch.setattr(
        validator,
        "execute_python_code",
        fail_execution,
    )

    with pytest.raises(validator.ScientificValidationError):
        validator.validate_scientific_code(
            "def calculate_gc_content(sequence): return 50"
        )


@pytest.mark.skipif(
    os.getenv("RUN_DOCKER_SECURITY_TESTS") != "1",
    reason="Set RUN_DOCKER_SECURITY_TESTS=1 to run Docker security tests.",
)
def test_infinite_loop_candidate_is_stopped_by_docker_timeout():
    with pytest.raises(validator.ScientificValidationError):
        validator.validate_scientific_code(
            """
def calculate_gc_content(sequence):
    while True:
        pass
""",
            timeout_seconds=3,
        )


@pytest.mark.parametrize("exception_name", ["SystemExit", "KeyboardInterrupt"])
def test_worker_captures_base_exceptions(exception_name):
    worker_input = json.dumps(
        {
            "source": (
                "def calculate_gc_content(sequence): "
                f"raise {exception_name}('candidate stopped')"
            ),
            "sequence": "ATGC",
        }
    )

    result = subprocess.run(
        ["python", "-I", "-c", validator._WORKER_SOURCE],
        input=worker_input,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0

    outcome = json.loads(result.stdout)

    assert outcome["kind"] == "exception"
    assert outcome["exception_type"] == exception_name
    assert outcome["message"] == "candidate stopped"
