"""Sandbox-based validation of AI-generated scientific Python code."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from typing import Any

from bio_toolkit.benchmark_dataset import load_evaluation_dataset
from bio_toolkit.sandbox_executor import (
    DockerExecutionResult,
    execute_python_code,
)

logger = logging.getLogger(__name__)

DEFAULT_REL_TOLERANCE = 1e-9
DEFAULT_ABS_TOLERANCE = 1e-9
MAX_CANDIDATE_SOURCE_BYTES = 64 * 1024
MAX_WORKER_ERROR_LENGTH = 1000


class ScientificValidationError(RuntimeError):
    """Raised when scientific validation cannot be completed."""


@dataclass(frozen=True)
class ScientificTestResult:
    """Result of validating one scientific benchmark case."""

    test_id: str
    test_name: str
    category: str
    difficulty: str
    passed: bool
    expected: Any
    actual: Any
    error: str | None = None


@dataclass(frozen=True)
class ScientificValidationReport:
    """Structured report containing scientific validation results."""

    candidate_name: str
    total_tests: int
    passed: int
    failed: int
    score_percentage: float
    execution_timed_out: bool
    output_truncated: bool
    execution_duration_seconds: float
    test_results: tuple[ScientificTestResult, ...]

    def to_dict(self) -> dict[str, Any]:
        """Convert the report into a JSON-compatible dictionary."""
        return asdict(self)


_WORKER_SOURCE = r"""
import contextlib
import json
import math
import sys
import io

MAX_CANDIDATE_LOG_BYTES = 4096

class CappedStringIO(io.StringIO):
    def write(self, value):
        remaining = MAX_CANDIDATE_LOG_BYTES - self.tell()
        if remaining <= 0:
            return len(value)
        return super().write(value[:remaining])

payload = json.load(sys.stdin)
namespace = {"__name__": "__candidate__"}

outcome = {}

try:
    with contextlib.redirect_stdout(CappedStringIO()):
        with contextlib.redirect_stderr(CappedStringIO()):
            exec(
                compile(payload["source"], "<candidate>", "exec"),
                namespace,
                namespace,
            )

            function = namespace.get("calculate_gc_content")

            if not callable(function):
                raise TypeError(
                    "Candidate must define calculate_gc_content(sequence)."
                )

            actual = function(payload["sequence"])

    if isinstance(actual, bool):
        serialized_actual = actual
    elif isinstance(actual, (int, float)):
        serialized_actual = actual if math.isfinite(actual) else repr(actual)
    elif actual is None or isinstance(actual, str):
        serialized_actual = actual
    else:
        serialized_actual = repr(actual)

    outcome = {
        "kind": "return",
        "actual": serialized_actual,
        "actual_type": type(actual).__name__,
    }

except BaseException as exc:
    outcome = {
        "kind": "exception",
        "exception_type": type(exc).__name__,
        "message": str(exc)[:1000],
    }

sys.stdout.write(json.dumps(outcome, allow_nan=False))
"""


def _validate_tolerance(value: float, name: str) -> None:
    """Validate a numerical comparison tolerance."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")

    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")


def _build_validation_program(
    candidate_source: str,
    test_cases: list[dict[str, Any]],
) -> str:
    """Build the trusted Docker-side supervisor program."""

    payload = json.dumps(
        {
            "source": candidate_source,
            "test_cases": test_cases,
        },
        ensure_ascii=True,
        allow_nan=False,
    )

    return (
        "import json\n"
        "import subprocess\n"
        "import sys\n"
        "import threading\n"
        "\n"
        f"PAYLOAD = json.loads({payload!r})\n"
        f"WORKER_SOURCE = {_WORKER_SOURCE!r}\n"
        "WORKER_TIMEOUT = 2.0\n"
        "MAX_OUTPUT = 64 * 1024\n"
        "MAX_ERROR = 1000\n"
        "\n"
        "def drain(stream, buffer, state):\n"
        "    try:\n"
        "        while True:\n"
        "            chunk = stream.read(8192)\n"
        "            if not chunk:\n"
        "                break\n"
        "            remaining = MAX_OUTPUT - len(buffer)\n"
        "            if remaining > 0:\n"
        "                buffer.extend(chunk[:remaining])\n"
        "            if len(chunk) > remaining:\n"
        "                state['truncated'] = True\n"
        "    except (OSError, ValueError):\n"
        "        state['error'] = True\n"
        "    finally:\n"
        "        stream.close()\n"
        "\n"
        "results = []\n"
        "\n"
        "for case in PAYLOAD['test_cases']:\n"
        "    worker_input = json.dumps({\n"
        "        'source': PAYLOAD['source'],\n"
        "        'sequence': case['sequence'],\n"
        "    }).encode('utf-8')\n"
        "    worker = None\n"
        "    outcome = None\n"
        "    stdout_buffer = bytearray()\n"
        "    stderr_buffer = bytearray()\n"
        "    stdout_state = {}\n"
        "    stderr_state = {}\n"
        "\n"
        "    try:\n"
        "        worker = subprocess.Popen(\n"
        "            [sys.executable, '-I', '-c', WORKER_SOURCE],\n"
        "            stdin=subprocess.PIPE,\n"
        "            stdout=subprocess.PIPE,\n"
        "            stderr=subprocess.PIPE,\n"
        "            shell=False,\n"
        "        )\n"
        "        stdout_thread = threading.Thread(\n"
        "            target=drain, args=(worker.stdout, stdout_buffer, stdout_state),\n"
        "            daemon=True,\n"
        "        )\n"
        "        stderr_thread = threading.Thread(\n"
        "            target=drain, args=(worker.stderr, stderr_buffer, stderr_state),\n"
        "            daemon=True,\n"
        "        )\n"
        "        stdout_thread.start()\n"
        "        stderr_thread.start()\n"
        "        worker.stdin.write(worker_input)\n"
        "        worker.stdin.close()\n"
        "        try:\n"
        "            worker.wait(timeout=WORKER_TIMEOUT)\n"
        "        except subprocess.TimeoutExpired:\n"
        "            worker.kill()\n"
        "            worker.wait()\n"
        "            outcome = {\n"
        "                'kind': 'worker_error',\n"
        "                'message': 'Candidate exceeded the worker time limit.',\n"
        "            }\n"
        "        stdout_thread.join(timeout=1)\n"
        "        stderr_thread.join(timeout=1)\n"
        "        if outcome is None and (stdout_thread.is_alive() or stderr_thread.is_alive()):\n"  # noqa: E501
        "            outcome = {'kind': 'worker_error', 'message': 'Worker output stream did not close.'}\n"  # noqa: E501
        "        if outcome is None and (stdout_state.get('truncated') or stderr_state.get('truncated')):\n"  # noqa: E501
        "            outcome = {'kind': 'worker_error', 'message': 'Worker output exceeded the configured limit.'}\n"  # noqa: E501
        "        if outcome is None and (stdout_state.get('error') or stderr_state.get('error')):\n"  # noqa: E501
        "            outcome = {'kind': 'worker_error', 'message': 'Could not read worker output.'}\n"  # noqa: E501
        "        if outcome is None and worker.returncode != 0:\n"
        "            outcome = {\n"
        "                'kind': 'worker_error',\n"
        "                'message': stderr_buffer.decode('utf-8', errors='replace')[-MAX_ERROR:],\n"  # noqa: E501
        "            }\n"
        "        if outcome is None:\n"
        "            try:\n"
        "                outcome = json.loads(stdout_buffer.decode('utf-8'))\n"
        "            except (UnicodeDecodeError, json.JSONDecodeError):\n"
        "                outcome = {'kind': 'worker_error', 'message': 'Worker returned malformed output.'}\n"  # noqa: E501
        "    except (OSError, BrokenPipeError) as exc:\n"
        "        outcome = {'kind': 'worker_error', 'message': str(exc)[:MAX_ERROR]}\n"
        "    finally:\n"
        "        if worker is not None and worker.poll() is None:\n"
        "            worker.kill()\n"
        "            worker.wait()\n"
        "        if worker is not None and worker.stdin is not None and not worker.stdin.closed:\n"  # noqa: E501
        "            worker.stdin.close()\n"
        "\n"
        "    results.append({\n"
        "        'test_id': case['id'],\n"
        "        'outcome': outcome,\n"
        "    })\n"
        "\n"
        "print(json.dumps({'results': results}, allow_nan=False))\n"
    )


def _evaluate_outcome(
    case: dict[str, Any],
    outcome: dict[str, Any],
    relative_tolerance: float,
    absolute_tolerance: float,
) -> ScientificTestResult:
    """Compare one isolated worker outcome against its trusted reference."""

    expected = case.get("expected")
    actual = outcome.get("actual")
    error = None
    passed = False

    if outcome.get("kind") == "worker_error":
        error = outcome.get("message", "Candidate worker failed.")

    elif outcome.get("kind") == "exception":
        exception_type = outcome.get("exception_type")
        actual = exception_type

        if case.get("expected_exception") == exception_type:
            passed = True
        elif "expected_exception" in case:
            error = (
                f"Expected {case['expected_exception']}, but received {exception_type}."
            )
        else:
            error = (
                f"{exception_type}: "
                f"{outcome.get('message', 'Candidate raised an exception.')}"
            )

    elif outcome.get("kind") == "return":
        if "expected_exception" in case:
            error = "Expected an exception, but the candidate returned a value."

        elif (
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and math.isfinite(actual)
            and 0 <= actual <= 100
            and isinstance(expected, (int, float))
            and not isinstance(expected, bool)
            and math.isfinite(expected)
        ):
            passed = math.isclose(
                float(actual),
                float(expected),
                rel_tol=relative_tolerance,
                abs_tol=absolute_tolerance,
            )

            if not passed:
                error = "Scientific result does not match the reference value."

        else:
            error = "Candidate returned a non-numeric or out-of-range result."

    else:
        error = "Candidate returned an unknown worker outcome."

    return ScientificTestResult(
        test_id=case["id"],
        test_name=case["name"],
        category=case["category"],
        difficulty=case["difficulty"],
        passed=passed,
        expected=(
            case["expected_exception"] if "expected_exception" in case else expected
        ),
        actual=actual,
        error=error,
    )


def _parse_execution_results(
    execution: DockerExecutionResult,
    candidate_name: str,
    test_cases: list[dict[str, Any]],
    relative_tolerance: float,
    absolute_tolerance: float,
) -> ScientificValidationReport:
    """Parse Docker output and calculate trusted scientific scores."""

    if execution.timed_out:
        raise ScientificValidationError(
            "Scientific validation exceeded the execution timeout."
        )

    if execution.returncode != 0:
        raise ScientificValidationError(
            f"Sandbox execution failed: {execution.stderr[-1000:]}"
        )

    if execution.output_truncated:
        raise ScientificValidationError(
            "Scientific validation output exceeded the configured limit."
        )

    try:
        payload = json.loads(execution.stdout)
    except json.JSONDecodeError as exc:
        raise ScientificValidationError(
            "Sandbox returned invalid validation JSON."
        ) from exc

    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ScientificValidationError(
            "Sandbox returned an invalid validation report structure."
        )

    raw_results = payload["results"]

    if len(raw_results) != len(test_cases):
        raise ScientificValidationError(
            "Validation report does not contain the expected number of tests."
        )

    test_results = []

    for case, raw_result in zip(test_cases, raw_results, strict=True):
        if (
            not isinstance(raw_result, dict)
            or raw_result.get("test_id") != case["id"]
            or not isinstance(raw_result.get("outcome"), dict)
        ):
            raise ScientificValidationError(
                f"Malformed validation result for {case['id']}."
            )

        test_results.append(
            _evaluate_outcome(
                case,
                raw_result["outcome"],
                relative_tolerance,
                absolute_tolerance,
            )
        )

    total = len(test_results)
    passed = sum(result.passed for result in test_results)
    failed = total - passed

    return ScientificValidationReport(
        candidate_name=candidate_name,
        total_tests=total,
        passed=passed,
        failed=failed,
        score_percentage=round(passed / total * 100, 2) if total else 0.0,
        execution_timed_out=execution.timed_out,
        output_truncated=execution.output_truncated,
        execution_duration_seconds=execution.duration_seconds,
        test_results=tuple(test_results),
    )


def validate_scientific_code(
    candidate_source: str,
    candidate_name: str = "AI candidate",
    timeout_seconds: float = 10.0,
    relative_tolerance: float = DEFAULT_REL_TOLERANCE,
    absolute_tolerance: float = DEFAULT_ABS_TOLERANCE,
) -> ScientificValidationReport:
    """Evaluate generated scientific code inside the Docker sandbox."""

    if not isinstance(candidate_source, str):
        raise TypeError("candidate_source must be a string")

    if not candidate_source.strip():
        raise ValueError("candidate_source cannot be empty")

    if len(candidate_source.encode("utf-8")) > MAX_CANDIDATE_SOURCE_BYTES:
        raise ValueError("candidate_source exceeds the 64 KiB source limit")

    if not isinstance(candidate_name, str) or not candidate_name.strip():
        raise ValueError("candidate_name must be a non-empty string")

    if isinstance(timeout_seconds, bool) or not isinstance(
        timeout_seconds, (int, float)
    ):
        raise TypeError("timeout_seconds must be a number")

    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and greater than zero")

    _validate_tolerance(relative_tolerance, "relative_tolerance")
    _validate_tolerance(absolute_tolerance, "absolute_tolerance")

    logger.info(
        "Starting scientific code validation for candidate '%s'.",
        candidate_name,
    )

    dataset = load_evaluation_dataset()

    logger.info(
        "Loaded %s scientific validation test cases.",
        len(dataset["test_cases"]),
    )

    validation_program = _build_validation_program(
        candidate_source,
        dataset["test_cases"],
    )

    execution = execute_python_code(
        validation_program,
        timeout_seconds=timeout_seconds,
    )

    logger.info(
        "Scientific sandbox execution completed in %.3f seconds.",
        execution.duration_seconds,
    )

    report = _parse_execution_results(
        execution,
        candidate_name,
        dataset["test_cases"],
        relative_tolerance,
        absolute_tolerance,
    )

    logger.info(
        "Scientific validation completed: %s/%s tests passed (%.2f%%).",
        report.passed,
        report.total_tests,
        report.score_percentage,
    )

    return report
