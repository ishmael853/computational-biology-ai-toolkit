import asyncio
import json

import httpx
import pytest

from bio_toolkit.ai_benchmark_runner import run_ai_benchmark
from bio_toolkit.api.app import create_app
from bio_toolkit.api.users import create_user
from bio_toolkit.benchmark_dataset import load_evaluation_dataset
from bio_toolkit.persistence.config import load_database_settings
from bio_toolkit.persistence.database import (
    create_database_engine,
    create_session_factory,
)
from bio_toolkit.persistence.models import Base
from bio_toolkit.provider_interface import GenerationRequest, GenerationResponse
from bio_toolkit.worker import ExperimentWorker


class DeterministicProvider:
    """Return the benchmark dataset's expected answers without external services."""

    provider_name = "ollama"

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        dataset = load_evaluation_dataset()
        matching_case = next(
            case
            for case in dataset["test_cases"]
            if json.dumps(case["sequence"]) in request.prompt
        )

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


@pytest.fixture
def session_factory():
    engine = create_database_engine(load_database_settings({"APP_ENV": "testing"}))
    Base.metadata.create_all(engine)
    yield create_session_factory(engine)
    engine.dispose()


@pytest.fixture
def workflow_api(session_factory, monkeypatch):
    monkeypatch.setenv(
        "JWT_SECRET_KEY",
        "test-secret-key-that-is-at-least-32-bytes",
    )
    app = create_app(session_factory)

    def request(method, path, token=None, **kwargs):
        if token is not None:
            kwargs.setdefault("headers", {})["Authorization"] = f"Bearer {token}"

        async def make_request():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                return await client.request(method, path, **kwargs)

        return asyncio.run(make_request())

    def register_and_login(email, role="researcher"):
        with session_factory() as session:
            create_user(
                session,
                email,
                "Strong-Password-123!",
                role=role,
            )
            session.commit()

        response = request(
            "POST",
            "/api/v1/auth/token",
            json={
                "email": email,
                "password": "Strong-Password-123!",
            },
        )
        assert response.status_code == 200
        return response.json()["access_token"]

    return request, register_and_login


def test_experiment_api_worker_and_comparison_complete_end_to_end(
    workflow_api,
    session_factory,
):
    request, register_and_login = workflow_api
    token = register_and_login("workflow-owner@example.com")

    # Authenticate and verify the current-user endpoint.
    identity = request("GET", "/api/v1/auth/me", token)
    assert identity.status_code == 200
    assert identity.json()["role"] == "researcher"

    # Create an experiment through the API.
    created = request(
        "POST",
        "/api/v1/experiments",
        token,
        json={
            "name": "End-to-end benchmark study",
            "description": "Integration workflow verification",
            "configuration": {"purpose": "integration-test"},
        },
    )
    assert created.status_code == 201
    experiment_id = created.json()["id"]

    # Queue two runs through the authenticated API.
    run_ids = []
    for model_name in ("integration-model-a", "integration-model-b"):
        response = request(
            "POST",
            f"/api/v1/experiments/{experiment_id}/runs",
            token,
            json={
                "provider": "ollama",
                "model_name": model_name,
                "prompt_version": "gc-content-v2",
                "configuration_snapshot": {
                    "temperature": 0.0,
                    "seed": 42,
                },
            },
        )
        assert response.status_code == 201
        assert response.json()["status"] == "pending"
        run_ids.append(response.json()["id"])

    # Execute both queued runs through the real worker lifecycle.
    worker = ExperimentWorker(
        session_factory,
        "end-to-end-worker",
        provider_factory=lambda _: DeterministicProvider(),
        benchmark_runner=run_ai_benchmark,
    )

    assert worker.run_once() == "completed"
    assert worker.run_once() == "completed"
    assert worker.run_once() is None

    # Retrieve and verify persisted runs through the API.
    listed = request(
        "GET",
        f"/api/v1/experiments/{experiment_id}/runs",
        token,
    )
    assert listed.status_code == 200

    runs = listed.json()
    assert len(runs) == 2
    assert {run["id"] for run in runs} == set(run_ids)
    assert all(run["status"] == "completed" for run in runs)

    # Confirm comparison uses the persisted benchmark reports.
    comparison = request(
        "GET",
        f"/api/v1/experiments/{experiment_id}/comparison",
        token,
    )
    assert comparison.status_code == 200
    assert comparison.json()["model_count"] == 2
    assert {item["model_name"] for item in comparison.json()["model_comparison"]} == {
        "integration-model-a",
        "integration-model-b",
    }

    # Verify JSON report export.
    exported = request(
        "GET",
        f"/api/v1/experiments/{experiment_id}/comparison/report",
        token,
    )
    assert exported.status_code == 200
    report = exported.json()
    assert report["report_type"] == "persisted_experiment_comparison"
    assert report["experiment"]["id"] == experiment_id
    assert report["experiment"]["name"] == "End-to-end benchmark study"
    assert report["comparison"]["model_count"] == 2
    assert report["persistence"]["completed_runs"] == 2
    assert report["generated_at_utc"]

    # Verify experiment ownership is enforced for another researcher.
    other_token = register_and_login("workflow-other@example.com")
    inaccessible = request(
        "GET",
        f"/api/v1/experiments/{experiment_id}",
        other_token,
    )
    assert inaccessible.status_code == 404


def test_authenticated_genome_analysis_workflow(workflow_api):
    request, register_and_login = workflow_api
    token = register_and_login("genome-workflow@example.com")

    response = request(
        "POST",
        "/api/v1/genomes/analyze",
        token,
        files={
            "file": (
                "integration-sample.fasta",
                b">genome_1\nATGCGC\n",
                "text/plain",
            )
        },
        data={
            "include_windows": "true",
            "window_size": "4",
            "step_size": "2",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["record_count"] == 1

    result = payload["analyses"]["sequence"][0]
    assert result["sequence_id"] == "genome_1"
    assert result["GC_content"] == 66.67
    assert result["gc_windows"] == [
        {"start": 1, "end": 4, "length": 4, "GC_content": 50},
        {"start": 3, "end": 6, "length": 4, "GC_content": 100},
    ]
