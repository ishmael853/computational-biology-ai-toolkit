from __future__ import annotations

import ast
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.bio_toolkit.execution_reporting import (
    classify_execution_error,
    create_execution_report,
    create_report_from_validation,
    save_execution_report,
)
from src.bio_toolkit.ollama_provider import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    OllamaProviderError,
    generate_ollama_response,
)
from src.bio_toolkit.sandbox_config import SandboxResourceLimits
from src.bio_toolkit.scientific_validator import (
    ScientificValidationError,
    validate_scientific_code,
)

DEFAULT_CANDIDATE_NAME = "Ollama Scientific Code Candidate"
DEFAULT_GENERATION_TIMEOUT = 120
DEFAULT_VALIDATION_TIMEOUT = 60

REQUIRED_FUNCTION_NAME = "calculate_gc_content"
MAX_GENERATED_CODE_BYTES = 64 * 1024

GC_CONTENT_GENERATION_PROMPT = """
You are a scientific Python programmer.

Implement a function named calculate_gc_content(sequence).

Requirements:

1. Accept a DNA sequence as a string.
2. Treat nucleotide symbols as case-insensitive.
3. Ignore leading and trailing whitespace.
4. Reject empty sequences with ValueError.
5. Reject unsupported characters with ValueError.
6. Reject internal whitespace.
7. Support all standard IUPAC nucleotide symbols.

Use these GC contributions:

A = 0
T = 0
G = 1
C = 1
R = 0.5
Y = 0.5
K = 0.5
M = 0.5
S = 1
W = 0
B = 2/3
D = 1/3
H = 1/3
V = 2/3
N = 0.5

Calculate the mean contribution across all sequence characters,
multiply by 100, and round to two decimal places.

Required algorithm:

Create a dictionary mapping every supported nucleotide symbol
  to its exact GC contribution.
- Normalize the sequence using uppercase and strip leading/trailing whitespace.
- Check that the sequence is not empty.
- Check every character against the dictionary keys.
- Reject internal whitespace and unsupported symbols.
- Calculate the sum of the dictionary contributions for every character.
- Divide that sum by the total number of characters.
- Multiply by 100 and round to two decimal places.
- Do not count only G and C. Ambiguous IUPAC symbols must
  contribute their specified fractional values.

Implementation requirements:

- Use Python.
- Define calculate_gc_content(sequence).
- Return a numerical percentage for valid sequences.
- Raise ValueError for invalid sequences.
- Do not include test data or expected benchmark results.
- Do not use external libraries.
- Do not execute code or access the filesystem.
- Return exactly one valid JSON object.
- The JSON object must contain one key named "code".
- The "code" value must be a string containing the complete Python implementation.
- Do not include Markdown code fences.
- Do not include explanations or additional JSON keys.
""".strip()


def parse_generated_python_code(content: str) -> str:
    """Extract and validate Python source from an Ollama JSON response."""

    try:
        response = json.loads(content)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Ollama returned invalid JSON.") from exc

    if not isinstance(response, dict) or set(response) != {"code"}:
        raise ValueError("Response must contain exactly one 'code' field.")

    source_code = response["code"]

    if not isinstance(source_code, str) or not source_code.strip():
        raise ValueError("Generated Python code must be a non-empty string.")

    if len(source_code.encode("utf-8")) > MAX_GENERATED_CODE_BYTES:
        raise ValueError("Generated Python code exceeds the permitted size.")

    try:
        syntax_tree = ast.parse(source_code)
    except SyntaxError as exc:
        raise ValueError("Generated code contains invalid Python syntax.") from exc

    required_functions = [
        node
        for node in syntax_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == REQUIRED_FUNCTION_NAME
    ]

    if len(required_functions) != 1:
        raise ValueError(
            f"Generated code must define exactly one {REQUIRED_FUNCTION_NAME} function."
        )

    if isinstance(required_functions[0], ast.AsyncFunctionDef):
        raise ValueError("The required function must be synchronous.")

    return source_code


def run_ollama_sandbox_evaluation(
    model_name: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    candidate_name: str = DEFAULT_CANDIDATE_NAME,
    generation_timeout: int = DEFAULT_GENERATION_TIMEOUT,
    validation_timeout: float = DEFAULT_VALIDATION_TIMEOUT,
    output_path: str | Path | None = None,
) -> Any:
    """Generate Python code with Ollama and evaluate it inside Docker."""

    if not isinstance(candidate_name, str) or not candidate_name.strip():
        raise ValueError("candidate_name must be a non-empty string.")

    if (
        isinstance(generation_timeout, bool)
        or not isinstance(generation_timeout, int)
        or generation_timeout <= 0
    ):
        raise ValueError("generation_timeout must be a positive integer.")

    if (
        isinstance(validation_timeout, bool)
        or not isinstance(validation_timeout, (int, float))
        or not 0 < validation_timeout <= 60
    ):
        raise ValueError("validation_timeout must be between 0 and 60 seconds.")

    resource_limits = SandboxResourceLimits()

    try:
        provider_response = generate_ollama_response(
            prompt=GC_CONTENT_GENERATION_PROMPT,
            model_name=model_name,
            base_url=base_url,
            timeout=generation_timeout,
        )

        content = provider_response["message"]["content"]
        source_code = parse_generated_python_code(content)

    except (OllamaProviderError, ValueError, KeyError) as exc:
        error = classify_execution_error(
            exception_type=type(exc).__name__,
            message=str(exc),
        )

        report = create_execution_report(
            candidate_name=candidate_name,
            total_tests=0,
            passed_tests=0,
            failed_tests=0,
            score_percentage=0.0,
            duration_seconds=0.0,
            error_summary=(error,),
            resource_limits=asdict(resource_limits),
            execution_metadata={
                "provider": "Ollama",
                "model_name": model_name,
                "generation_completed": False,
                "docker_validation_started": False,
            },
        )

    else:
        try:
            validation_report = validate_scientific_code(
                candidate_source=source_code,
                candidate_name=candidate_name,
                timeout_seconds=validation_timeout,
            )

            report = create_report_from_validation(
                validation_report=validation_report,
                resource_limits=resource_limits,
            )

        except ScientificValidationError as exc:
            error = classify_execution_error(
                exception_type="ScientificValidationError",
                message=str(exc),
            )

            report = create_execution_report(
                candidate_name=candidate_name,
                total_tests=0,
                passed_tests=0,
                failed_tests=0,
                score_percentage=0.0,
                duration_seconds=0.0,
                error_summary=(error,),
                resource_limits=asdict(resource_limits),
                execution_metadata={
                    "provider": "Ollama",
                    "model_name": model_name,
                    "generation_completed": True,
                    "docker_validation_started": True,
                },
            )

    if output_path is not None:
        save_execution_report(report, output_path)

    return report
