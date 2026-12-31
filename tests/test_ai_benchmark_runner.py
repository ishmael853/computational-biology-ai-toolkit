import json
from pathlib import Path

import pytest

from bio_toolkit.ai_benchmark_runner import (
    SAFE_PROVIDER_ERROR_MESSAGE,
    build_gc_prompt,
    parse_model_answer,
    run_ai_benchmark,
)
from bio_toolkit.benchmark_dataset import load_evaluation_dataset
from bio_toolkit.provider_interface import (
    AIProviderError,
    GenerationRequest,
    GenerationResponse,
)


class FakeProvider:
    """Deterministic provider for testing the generic benchmark runner."""

    provider_name = "Fake Provider"

    def __init__(self, fail_on: set[str] | None = None) -> None:
        self.fail_on = fail_on or set()
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)

        dataset = load_evaluation_dataset()

        matching_case = next(
            case
            for case in dataset["test_cases"]
            if json.dumps(case["sequence"]) in request.prompt
        )

        if matching_case["id"] in self.fail_on:
            raise AIProviderError("Simulated provider failure.")

        if "expected_exception" in matching_case:
            content = json.dumps({"error_type": matching_case["expected_exception"]})
        else:
            content = json.dumps({"answer": matching_case["expected"]})

        return GenerationResponse(
            provider=self.provider_name,
            model_name=request.model_name,
            content=content,
            raw_response={"content": content},
        )


class MetadataProvider(FakeProvider):
    """Provider returning optional usage and completion metadata."""

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        generated = super().generate(request)

        return GenerationResponse(
            provider=generated.provider,
            model_name=generated.model_name,
            content=generated.content,
            raw_response=generated.raw_response,
            usage={
                "prompt_eval_count": 10,
                "eval_count": 5,
            },
            finish_reason="stop",
        )


class GeminiMetadataProvider(FakeProvider):
    """Provider returning Gemini-style token usage metadata."""

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        generated = super().generate(request)

        return GenerationResponse(
            provider="Gemini",
            model_name=generated.model_name,
            content=generated.content,
            raw_response=generated.raw_response,
            usage={
                "prompt_token_count": 12,
                "candidates_token_count": 8,
                "total_token_count": 20,
                "cached_content_token_count": 2,
                "thoughts_token_count": 3,
                "tool_use_prompt_token_count": 1,
            },
            finish_reason="STOP",
        )


class InvalidResponseProvider:
    """Provider that returns malformed structured output."""

    provider_name = "Invalid Provider"

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        return GenerationResponse(
            provider=self.provider_name,
            model_name=request.model_name,
            content="This is not JSON.",
            raw_response={"content": "This is not JSON."},
        )


def test_generic_runner_uses_reproducible_generation_settings():
    provider = FakeProvider()
    report = run_ai_benchmark(provider=provider, model_name="test-model")
    assert len(provider.requests) == 15
    assert all(request.temperature == 0.0 for request in provider.requests)
    assert all(request.seed == 42 for request in provider.requests)
    assert report["execution"]["temperature"] == 0.0
    assert report["execution"]["seed"] == 42
    assert report["evaluation_metadata"]["model_name"] == "test-model"


def test_generic_runner_records_raw_response_diagnostics():
    report = run_ai_benchmark(
        provider=FakeProvider(),
        model_name="test-model",
    )

    diagnostics = report["response_diagnostics"]

    assert len(diagnostics) == 15

    first = diagnostics[0]

    assert first["case_id"] == "DNA001"
    assert first["parse_status"] == "parsed_answer"
    assert json.loads(first["raw_response"]) == {"answer": 50.0}
    assert first["raw_response_length"] == len(first["raw_response"])
    assert first["truncated"] is False


def test_generic_runner_distinguishes_valid_error_classifications():
    report = run_ai_benchmark(
        provider=FakeProvider(),
        model_name="test-model",
    )

    diagnostics = {item["case_id"]: item for item in report["response_diagnostics"]}

    assert diagnostics["DNA008"]["parse_status"] == "parsed_error"
    assert json.loads(diagnostics["DNA008"]["raw_response"]) == {
        "error_type": "ValueError"
    }


def test_generic_runner_records_invalid_raw_responses():
    report = run_ai_benchmark(
        provider=InvalidResponseProvider(),
        model_name="test-model",
    )

    diagnostics = report["response_diagnostics"]

    assert len(diagnostics) == 15
    assert all(item["parse_status"] == "invalid_model_response" for item in diagnostics)
    assert all(item["raw_response"] == "This is not JSON." for item in diagnostics)


def test_generic_runner_records_provider_errors_without_raw_responses():
    report = run_ai_benchmark(
        provider=FakeProvider(fail_on={"DNA001"}),
        model_name="test-model",
    )

    diagnostic = report["response_diagnostics"][0]

    assert diagnostic == {
        "case_id": "DNA001",
        "parse_status": "provider_error",
        "raw_response": None,
        "raw_response_length": 0,
        "truncated": False,
    }


def test_generic_runner_truncates_long_raw_responses():
    class LongResponseProvider:
        provider_name = "Long Response Provider"

        def generate(self, request: GenerationRequest) -> GenerationResponse:
            content = "x" * 5000

            return GenerationResponse(
                provider=self.provider_name,
                model_name=request.model_name,
                content=content,
                raw_response={"content": content},
            )

    report = run_ai_benchmark(
        provider=LongResponseProvider(),
        model_name="test-model",
    )

    diagnostic = report["response_diagnostics"][0]

    assert diagnostic["parse_status"] == "invalid_model_response"
    assert len(diagnostic["raw_response"]) == 4096
    assert diagnostic["raw_response_length"] == 5000
    assert diagnostic["truncated"] is True


class SensitiveErrorProvider:
    """Provider that raises an error containing sensitive diagnostic text."""

    provider_name = "Sensitive Error Provider"

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        raise AIProviderError(
            "HTTP 500 https://user:password@example.com "
            "Authorization: Bearer secret-token"
        )


def test_build_gc_prompt_includes_sequence_and_scientific_rules():
    case = {
        "sequence": "ATGC",
        "expected": 50.0,
    }

    prompt = build_gc_prompt(case)

    assert '"ATGC"' in prompt
    assert "GC content" in prompt
    assert "ValueError" in prompt
    assert "50.0" not in prompt


@pytest.mark.parametrize(
    "sequence",
    [None, 123, [], {}],
)
def test_build_gc_prompt_rejects_non_string_sequence(sequence):
    with pytest.raises(ValueError, match="sequence must be a string"):
        build_gc_prompt({"sequence": sequence})


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"answer": 50.0}', {"answer": 50.0}),
        ('{"answer": 0}', {"answer": 0}),
        ('{"error_type": "ValueError"}', {"error_type": "ValueError"}),
        ("invalid", {"error_type": "InvalidModelResponse"}),
        ("[]", {"error_type": "InvalidModelResponse"}),
        ('{"answer": true}', {"error_type": "InvalidModelResponse"}),
        ('{"answer": NaN}', {"error_type": "InvalidModelResponse"}),
        ('{"answer": 50, "extra": 1}', {"error_type": "InvalidModelResponse"}),
        ('{"error_type": ""}', {"error_type": "InvalidModelResponse"}),
    ],
)
def test_parse_model_answer(content, expected):
    assert parse_model_answer(content) == expected


def test_generic_runner_passes_all_cases():
    provider = FakeProvider()

    report = run_ai_benchmark(
        provider=provider,
        model_name="test-model",
    )

    assert report["summary"]["total_tests"] == 15
    assert report["summary"]["passed"] == 15
    assert report["summary"]["failed"] == 0
    assert report["summary"]["score_percentage"] == 100.0
    assert len(provider.requests) == 15


def test_generic_runner_records_execution_metadata():
    report = run_ai_benchmark(
        provider=FakeProvider(),
        model_name="test-model",
    )

    execution = report["execution"]

    assert execution["provider"] == "Fake Provider"
    assert execution["model_name"] == "test-model"
    assert execution["prompt_version"] == "gc-content-v2"
    assert execution["timeout_seconds"] == 120
    assert isinstance(execution["duration_seconds"], float)
    assert execution["duration_seconds"] >= 0
    assert execution["cases_submitted"] == 15
    assert execution["dataset_cases"] == 15
    assert execution["successful_generations"] == 15
    assert execution["observed_providers"] == ["Fake Provider"]
    assert execution["observed_models"] == ["test-model"]
    assert execution["usage_totals"] == {}
    assert execution["finish_reasons"] == {}
    assert execution["provider_errors"] == []


def test_generic_runner_aggregates_provider_execution_metadata():
    report = run_ai_benchmark(
        provider=MetadataProvider(),
        model_name="test-model",
        timeout=45,
    )

    execution = report["execution"]

    assert execution["timeout_seconds"] == 45
    assert execution["successful_generations"] == 15
    assert execution["observed_providers"] == ["Fake Provider"]
    assert execution["observed_models"] == ["test-model"]
    assert execution["usage_totals"] == {
        "prompt_eval_count": 150,
        "eval_count": 75,
    }
    assert execution["finish_reasons"] == {"stop": 15}


def test_generic_runner_aggregates_gemini_usage_metadata():
    report = run_ai_benchmark(
        provider=GeminiMetadataProvider(),
        model_name="gemini-test-model",
        timeout=45,
    )

    execution = report["execution"]

    assert execution["successful_generations"] == 15
    assert execution["observed_providers"] == ["Gemini"]
    assert execution["observed_models"] == ["gemini-test-model"]
    assert execution["usage_totals"] == {
        "prompt_token_count": 180,
        "candidates_token_count": 120,
        "total_token_count": 300,
        "cached_content_token_count": 30,
        "thoughts_token_count": 45,
        "tool_use_prompt_token_count": 15,
    }
    assert execution["finish_reasons"] == {"STOP": 15}


def test_generic_runner_records_partial_generation_success():
    provider = FakeProvider(fail_on={"DNA001", "DNA003"})

    report = run_ai_benchmark(
        provider=provider,
        model_name="test-model",
    )

    execution = report["execution"]

    assert execution["cases_submitted"] == 15
    assert execution["successful_generations"] == 13
    assert len(execution["provider_errors"]) == 2


def test_generic_runner_passes_standardized_generation_requests():
    provider = FakeProvider()

    run_ai_benchmark(
        provider=provider,
        model_name="test-model",
        timeout=45,
    )

    assert len(provider.requests) == 15

    for request in provider.requests:
        assert isinstance(request, GenerationRequest)
        assert request.model_name == "test-model"
        assert request.timeout == 45
        assert "GC content" in request.prompt


def test_generic_runner_classifies_provider_failures():
    provider = FakeProvider(fail_on={"DNA001"})

    report = run_ai_benchmark(
        provider=provider,
        model_name="test-model",
    )

    assert report["summary"]["failed"] == 1
    assert report["test_results"][0]["actual"] == "ProviderError"


def test_generic_runner_records_provider_error_diagnostics():
    provider = FakeProvider(fail_on={"DNA001", "DNA003"})

    report = run_ai_benchmark(
        provider=provider,
        model_name="test-model",
    )

    assert report["execution"]["provider_errors"] == [
        {
            "case_id": "DNA001",
            "error_type": "AIProviderError",
            "message": SAFE_PROVIDER_ERROR_MESSAGE,
        },
        {
            "case_id": "DNA003",
            "error_type": "AIProviderError",
            "message": SAFE_PROVIDER_ERROR_MESSAGE,
        },
    ]


def test_generic_runner_does_not_expose_raw_provider_error_messages():
    report = run_ai_benchmark(
        provider=SensitiveErrorProvider(),
        model_name="test-model",
    )

    diagnostics = report["execution"]["provider_errors"]

    assert len(diagnostics) == 15

    serialized_diagnostics = json.dumps(diagnostics)

    assert "password" not in serialized_diagnostics
    assert "secret-token" not in serialized_diagnostics
    assert "example.com" not in serialized_diagnostics
    assert "Authorization" not in serialized_diagnostics

    assert all(item["message"] == SAFE_PROVIDER_ERROR_MESSAGE for item in diagnostics)


def test_generic_runner_classifies_invalid_model_responses():
    report = run_ai_benchmark(
        provider=InvalidResponseProvider(),
        model_name="test-model",
    )

    assert report["summary"]["failed"] == 15

    for result in report["test_results"]:
        assert result["actual"] == "InvalidModelResponse"


def test_generic_runner_saves_report(tmp_path: Path):
    output_path = tmp_path / "reports" / "benchmark.json"

    report = run_ai_benchmark(
        provider=FakeProvider(),
        model_name="test-model",
        output_path=output_path,
    )

    saved_report = json.loads(output_path.read_text(encoding="utf-8"))

    assert saved_report == report
    assert output_path.exists()


def test_generic_runner_accepts_custom_prompt_version():
    report = run_ai_benchmark(
        provider=FakeProvider(),
        model_name="test-model",
        prompt_version="gc-content-v3",
    )

    assert report["execution"]["prompt_version"] == "gc-content-v3"


def test_generic_runner_rejects_provider_without_generate():
    with pytest.raises(TypeError, match="AIProvider"):
        run_ai_benchmark(
            provider=object(),
            model_name="test-model",
        )


@pytest.mark.parametrize(
    "model_name",
    ["", "   ", 123, None],
)
def test_generic_runner_rejects_invalid_model_name(model_name):
    with pytest.raises(ValueError, match="model_name"):
        run_ai_benchmark(
            provider=FakeProvider(),
            model_name=model_name,
        )


@pytest.mark.parametrize(
    "timeout",
    [0, -1, True, 1.5],
)
def test_generic_runner_rejects_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="timeout"):
        run_ai_benchmark(
            provider=FakeProvider(),
            model_name="test-model",
            timeout=timeout,
        )


def test_generic_runner_rejects_invalid_prompt_version():
    with pytest.raises(ValueError, match="prompt_version"):
        run_ai_benchmark(
            provider=FakeProvider(),
            model_name="test-model",
            prompt_version=" ",
        )


def test_generic_runner_reports_progress_for_each_case_and_completion():
    progress: list[tuple[int, int]] = []

    report = run_ai_benchmark(
        provider=FakeProvider(),
        model_name="test-model",
        progress_callback=lambda completed, total: progress.append((completed, total)),
    )

    assert report["summary"]["total_tests"] == 15
    assert progress == [(completed, 15) for completed in range(16)]


def test_generic_runner_rejects_non_callable_progress_callback():
    with pytest.raises(TypeError, match="progress_callback"):
        run_ai_benchmark(
            provider=FakeProvider(),
            model_name="test-model",
            progress_callback="invalid",
        )


def test_build_gc_prompt_v2_preserves_original_instructions():
    prompt = build_gc_prompt({"sequence": "ATGC"}, "gc-content-v2")
    assert "Calculate the GC content percentage" in prompt
    assert "Look up the GC contribution of each nucleotide" in prompt
    assert "CALCULATION EXAMPLE" not in prompt


def test_build_gc_prompt_v3_uses_calculation_only_instructions():
    prompt = build_gc_prompt({"sequence": "ATGC"}, "gc-content-v3")

    assert "Calculate the GC content percentage" in prompt
    assert "A=0, T=0, G=1, C=1" in prompt
    assert "Add all contributions, divide by the number of characters" in prompt
    assert '"ATGC"' in prompt
    assert '"answer": calculated_number' in prompt
    assert "ValueError" not in prompt
    assert "unsupported characters" not in prompt.lower()
    assert "internal whitespace" not in prompt.lower()
    assert "empty sequence" not in prompt.lower()
    assert "CALCULATION EXAMPLE" not in prompt


def test_build_gc_prompt_v4_numbers_sequence_positions():
    prompt = build_gc_prompt({"sequence": "GGGCCC"}, "gc-content-v4")

    assert "1: G" in prompt
    assert "2: G" in prompt
    assert "3: G" in prompt
    assert "4: C" in prompt
    assert "5: C" in prompt
    assert "6: C" in prompt
    assert "Original sequence:" in prompt
    assert "GC CONTRIBUTIONS" not in prompt
    assert '"answer": calculated_number' in prompt


@pytest.mark.parametrize(
    ("sequence", "expected_fragment"),
    [
        ("  atgc  ", "1: A"),
        ("AT GC", "[SPACE]"),
        ("", "(no characters)"),
    ],
)
def test_build_gc_prompt_v4_preserves_sequence_edge_cases(sequence, expected_fragment):
    prompt = build_gc_prompt({"sequence": sequence}, "gc-content-v4")

    assert expected_fragment in prompt
    assert "Reject an empty sequence" in prompt
    assert "Classify invalid sequences as ValueError" in prompt


def test_build_gc_prompt_rejects_unsupported_prompt_version():
    import pytest

    with pytest.raises(ValueError, match="Unsupported prompt_version"):
        build_gc_prompt({"sequence": "ATGC"}, "gc-content-v5")
