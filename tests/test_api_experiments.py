import asyncio
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from bio_toolkit.api.app import create_app
from bio_toolkit.api.security import create_access_token, load_auth_settings
from bio_toolkit.api.users import create_user
from bio_toolkit.persistence.config import load_database_settings
from bio_toolkit.persistence.database import (
    create_database_engine,
    create_session_factory,
)
from bio_toolkit.persistence.models import Base
from bio_toolkit.persistence.repository import ExperimentRepository


@pytest.fixture
def session_factory():
    engine = create_database_engine(load_database_settings({"APP_ENV": "testing"}))
    Base.metadata.create_all(engine)
    yield create_session_factory(engine)
    engine.dispose()


@pytest.fixture
def api(session_factory, monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-that-is-at-least-32-bytes")
    settings = load_auth_settings()

    def account(email, role):
        with session_factory() as session:
            user = create_user(session, email, "Strong-Password-123!", role=role)
            session.commit()
            return user.id

    def headers(user_id):
        return {"Authorization": f"Bearer {create_access_token(user_id, settings)}"}

    def request(method, path, user_id=None, **kwargs):
        if user_id is not None:
            kwargs.setdefault("headers", {}).update(headers(user_id))

        async def make_request():
            transport = httpx.ASGITransport(app=create_app(session_factory))
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                return await client.request(method, path, **kwargs)

        return asyncio.run(make_request())

    return account, request


def create_completed_comparison_run(
    session_factory, experiment_id, model_name, passed=True
):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        now = datetime.now(UTC) + timedelta(seconds=1)
        run = repository.create_run(
            experiment_id,
            "ollama",
            model_name,
            dataset_name="protein-validation",
            dataset_version="1",
            prompt_version="gc-content-v2",
        )
        claimed = repository.claim_next_run(
            f"worker-{model_name}", lease_seconds=60, now=now
        )
        assert claimed is not None

        report = {
            "evaluation_metadata": {
                "provider": "ollama",
                "model_name": model_name,
                "dataset_name": "protein-validation",
                "dataset_version": "1",
                "prompt_version": "gc-content-v2",
                "submitted_responses": 1,
                "total_test_cases": 1,
            },
            "summary": {
                "total_tests": 1,
                "passed": int(passed),
                "failed": int(not passed),
                "missing_responses": 0,
                "score_percentage": 100.0 if passed else 0.0,
            },
            "test_results": [
                {
                    "test_id": "DNA001",
                    "test_name": "DNA classification",
                    "description": "Classify a DNA sequence.",
                    "category": "sequence-analysis",
                    "difficulty": "easy",
                    "expected": "coding",
                    "actual": "coding" if passed else "noncoding",
                    "passed": passed,
                }
            ],
            "execution": {
                "provider": "ollama",
                "model_name": model_name,
                "prompt_version": "gc-content-v2",
                "duration_seconds": 1.0,
                "cases_submitted": 1,
                "dataset_cases": 1,
                "successful_generations": 1,
                "provider_errors": [],
                "usage_totals": {},
            },
        }
        repository.complete_claimed_run(
            run.id,
            f"worker-{model_name}",
            report,
            duration_seconds=1.0,
            now=now + timedelta(seconds=1),
        )
        session.commit()
        return run.id


def test_researcher_creates_owned_experiment(api):
    account, request = api
    researcher_id = account("researcher@example.com", "researcher")

    response = request(
        "POST",
        "/api/v1/experiments",
        researcher_id,
        json={
            "name": "Protein analysis",
            "description": "Initial study",
            "configuration": {"model": "qwen"},
        },
    )

    assert response.status_code == 201
    assert response.json()["owner_id"] == str(researcher_id)
    assert response.json()["name"] == "Protein analysis"


def test_viewer_cannot_create_experiment(api):
    account, request = api
    viewer_id = account("viewer@example.com", "viewer")

    response = request(
        "POST",
        "/api/v1/experiments",
        viewer_id,
        json={"name": "Unauthorized experiment"},
    )

    assert response.status_code == 403


def test_researcher_cannot_access_another_users_experiment(api, session_factory):
    account, request = api
    owner_id = account("owner@example.com", "researcher")
    other_id = account("other@example.com", "researcher")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Private experiment", owner_id=owner_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    response = request("GET", f"/api/v1/experiments/{experiment_id}", other_id)

    assert response.status_code == 404


def test_researcher_list_is_owner_scoped(api, session_factory):
    account, request = api
    owner_id = account("owner@example.com", "researcher")
    other_id = account("other@example.com", "researcher")

    with session_factory() as session:
        repository = ExperimentRepository(session)
        repository.create_experiment("Owned", owner_id=owner_id)
        repository.create_experiment("Other user's", owner_id=other_id)
        repository.create_experiment("Legacy unowned")
        session.commit()

    response = request("GET", "/api/v1/experiments", owner_id)

    assert response.status_code == 200
    assert [item["name"] for item in response.json()] == ["Owned"]


def test_admin_can_list_legacy_and_owned_experiments(api, session_factory):
    account, request = api
    researcher_id = account("researcher@example.com", "researcher")
    admin_id = account("admin@example.com", "admin")

    with session_factory() as session:
        repository = ExperimentRepository(session)
        repository.create_experiment("Owned", owner_id=researcher_id)
        repository.create_experiment("Legacy unowned")
        session.commit()

    response = request("GET", "/api/v1/experiments", admin_id)

    assert response.status_code == 200
    assert {item["name"] for item in response.json()} == {"Owned", "Legacy unowned"}


def test_researcher_can_patch_description_without_other_fields(api, session_factory):
    account, request = api
    researcher_id = account("researcher@example.com", "researcher")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Original", owner_id=researcher_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    response = request(
        "PATCH",
        f"/api/v1/experiments/{experiment_id}",
        researcher_id,
        json={"description": "Updated description"},
    )

    assert response.status_code == 200
    assert response.json()["name"] == "Original"
    assert response.json()["description"] == "Updated description"


@pytest.mark.parametrize("field", ["name", "configuration"])
def test_patch_rejects_explicit_null_required_fields(api, session_factory, field):
    account, request = api
    researcher_id = account("researcher@example.com", "researcher")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Original", owner_id=researcher_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    response = request(
        "PATCH",
        f"/api/v1/experiments/{experiment_id}",
        researcher_id,
        json={field: None},
    )

    assert response.status_code == 422


def test_create_rejects_client_supplied_owner_id(api):
    account, request = api
    researcher_id = account("researcher@example.com", "researcher")

    response = request(
        "POST",
        "/api/v1/experiments",
        researcher_id,
        json={"name": "Forged owner", "owner_id": str(researcher_id)},
    )

    assert response.status_code == 422


def test_experiment_endpoints_require_authentication(api):
    _, request = api

    response = request("GET", "/api/v1/experiments")

    assert response.status_code == 401


def test_researcher_creates_pending_run(api, session_factory):
    account, request = api
    researcher_id = account("researcher@example.com", "researcher")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Protein study", owner_id=researcher_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    response = request(
        "POST",
        f"/api/v1/experiments/{experiment_id}/runs",
        researcher_id,
        json={
            "provider": "ollama",
            "model_name": "qwen2.5:1.5b",
            "dataset_name": "protein-validation",
            "configuration_snapshot": {"temperature": 0.2},
        },
    )

    assert response.status_code == 201
    assert response.json()["status"] == "pending"
    assert response.json()["provider"] == "ollama"
    assert response.json()["experiment_id"] == experiment_id
    assert response.json()["attempt_count"] == 0
    assert response.json()["max_attempts"] == 3
    assert response.json()["available_at"] is not None


def test_viewer_cannot_create_run(api, session_factory):
    account, request = api
    researcher_id = account("researcher@example.com", "researcher")
    viewer_id = account("viewer@example.com", "viewer")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Protein study", owner_id=researcher_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    response = request(
        "POST",
        f"/api/v1/experiments/{experiment_id}/runs",
        viewer_id,
        json={"provider": "ollama", "model_name": "qwen"},
    )

    assert response.status_code == 403


def test_researcher_cannot_create_run_for_another_users_experiment(
    api, session_factory
):
    account, request = api
    owner_id = account("owner@example.com", "researcher")
    other_id = account("other@example.com", "researcher")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Private study", owner_id=owner_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    response = request(
        "POST",
        f"/api/v1/experiments/{experiment_id}/runs",
        other_id,
        json={"provider": "ollama", "model_name": "qwen"},
    )

    assert response.status_code == 404


def test_researcher_lists_only_runs_of_owned_experiment(api, session_factory):
    account, request = api
    researcher_id = account("researcher@example.com", "researcher")
    other_id = account("other@example.com", "researcher")

    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("My study", owner_id=researcher_id)
        repository.create_run(experiment.id, provider="ollama", model_name="qwen")
        other_experiment = repository.create_experiment(
            "Other study", owner_id=other_id
        )
        repository.create_run(
            other_experiment.id, provider="other", model_name="private-model"
        )
        experiment_id = str(experiment.id)
        session.commit()

    response = request(
        "GET", f"/api/v1/experiments/{experiment_id}/runs", researcher_id
    )

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["model_name"] == "qwen"


def test_researcher_cannot_list_runs_for_another_users_experiment(api, session_factory):
    account, request = api
    owner_id = account("owner@example.com", "researcher")
    other_id = account("other@example.com", "researcher")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Private study", owner_id=owner_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    response = request("GET", f"/api/v1/experiments/{experiment_id}/runs", other_id)

    assert response.status_code == 404


def test_researcher_can_retrieve_owned_experiment(api, session_factory):
    account, request = api
    researcher_id = account("reader@example.com", "researcher")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Readable experiment", owner_id=researcher_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    response = request("GET", f"/api/v1/experiments/{experiment_id}", researcher_id)

    assert response.status_code == 200
    assert response.json()["name"] == "Readable experiment"


def test_viewer_cannot_update_experiment(api, session_factory):
    account, request = api
    researcher_id = account("owner@example.com", "researcher")
    viewer_id = account("viewer@example.com", "viewer")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Protected experiment", owner_id=researcher_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    response = request(
        "PATCH",
        f"/api/v1/experiments/{experiment_id}",
        viewer_id,
        json={"description": "Unauthorized change"},
    )

    assert response.status_code == 403


def test_researcher_cannot_update_another_users_experiment(api, session_factory):
    account, request = api
    owner_id = account("owner@example.com", "researcher")
    other_id = account("other@example.com", "researcher")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Private experiment", owner_id=owner_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    response = request(
        "PATCH",
        f"/api/v1/experiments/{experiment_id}",
        other_id,
        json={"description": "Unauthorized change"},
    )

    assert response.status_code == 404


def test_patch_rejects_empty_update(api, session_factory):
    account, request = api
    researcher_id = account("editor@example.com", "researcher")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Unchanged experiment", owner_id=researcher_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    response = request(
        "PATCH",
        f"/api/v1/experiments/{experiment_id}",
        researcher_id,
        json={},
    )

    assert response.status_code == 422


def test_researcher_creates_run_with_custom_retry_limit(api, session_factory):
    account, request = api
    researcher_id = account("retry-owner@example.com", "researcher")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Retry policy test", owner_id=researcher_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    response = request(
        "POST",
        f"/api/v1/experiments/{experiment_id}/runs",
        researcher_id,
        json={
            "provider": "ollama",
            "model_name": "qwen2.5:1.5b",
            "max_attempts": 5,
        },
    )

    assert response.status_code == 201
    assert response.json()["attempt_count"] == 0
    assert response.json()["max_attempts"] == 5
    assert response.json()["available_at"] is not None


@pytest.mark.parametrize("max_attempts", [0, 11, -1])
def test_run_creation_rejects_invalid_retry_limits(api, session_factory, max_attempts):
    account, request = api
    researcher_id = account("invalid-retry@example.com", "researcher")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Invalid retry policy", owner_id=researcher_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    response = request(
        "POST",
        f"/api/v1/experiments/{experiment_id}/runs",
        researcher_id,
        json={
            "provider": "ollama",
            "model_name": "qwen2.5:1.5b",
            "max_attempts": max_attempts,
        },
    )

    assert response.status_code == 422


def test_researcher_cancels_pending_run(api, session_factory):
    account, request = api
    researcher_id = account("cancel-owner@example.com", "researcher")

    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment(
            "Cancellation test", owner_id=researcher_id
        )
        run = repository.create_run(experiment.id, provider="ollama", model_name="qwen")
        experiment_id = str(experiment.id)
        run_id = str(run.id)
        session.commit()

    response = request(
        "POST",
        f"/api/v1/experiments/{experiment_id}/runs/{run_id}/cancel",
        researcher_id,
    )

    assert response.status_code == 200
    assert response.json()["status"] == "cancelled"
    assert response.json()["cancel_requested_at"] is not None


def test_researcher_requests_cancellation_of_running_run(api, session_factory):
    account, request = api
    researcher_id = account("running-cancel@example.com", "researcher")

    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment(
            "Running cancellation test", owner_id=researcher_id
        )
        run = repository.create_run(experiment.id, provider="ollama", model_name="qwen")
        run_id = str(run.id)
        experiment_id = str(experiment.id)
        repository.claim_next_run("worker-1")
        session.commit()

    response = request(
        "POST",
        f"/api/v1/experiments/{experiment_id}/runs/{run_id}/cancel",
        researcher_id,
    )

    assert response.status_code == 200
    assert response.json()["status"] == "running"
    assert response.json()["cancel_requested_at"] is not None


def test_viewer_cannot_cancel_run(api, session_factory):
    account, request = api
    researcher_id = account("cancel-owner-2@example.com", "researcher")
    viewer_id = account("cancel-viewer@example.com", "viewer")

    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment(
            "Viewer cancellation test", owner_id=researcher_id
        )
        run = repository.create_run(experiment.id, provider="ollama", model_name="qwen")
        experiment_id = str(experiment.id)
        run_id = str(run.id)
        session.commit()

    response = request(
        "POST",
        f"/api/v1/experiments/{experiment_id}/runs/{run_id}/cancel",
        viewer_id,
    )

    assert response.status_code == 403


def test_researcher_cannot_cancel_another_users_run(api, session_factory):
    account, request = api
    owner_id = account("private-cancel-owner@example.com", "researcher")
    other_id = account("private-cancel-other@example.com", "researcher")

    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment(
            "Private cancellation test", owner_id=owner_id
        )
        run = repository.create_run(experiment.id, provider="ollama", model_name="qwen")
        experiment_id = str(experiment.id)
        run_id = str(run.id)
        session.commit()

    response = request(
        "POST",
        f"/api/v1/experiments/{experiment_id}/runs/{run_id}/cancel",
        other_id,
    )

    assert response.status_code == 404


def test_repeated_api_cancellation_is_idempotent(api, session_factory):
    account, request = api
    researcher_id = account("repeat-cancel@example.com", "researcher")

    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment(
            "Repeated API cancellation", owner_id=researcher_id
        )
        run = repository.create_run(experiment.id, provider="ollama", model_name="qwen")
        experiment_id = str(experiment.id)
        run_id = str(run.id)
        session.commit()

    url = f"/api/v1/experiments/{experiment_id}/runs/{run_id}/cancel"
    first = request("POST", url, researcher_id)
    second = request("POST", url, researcher_id)

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["status"] == "cancelled"
    assert second.json()["status"] == "cancelled"
    assert second.json()["cancel_requested_at"] == first.json()["cancel_requested_at"]


def test_viewer_can_compare_completed_experiment_runs(api, session_factory):
    account, request = api
    account("comparison-owner@example.com", "researcher")
    viewer_id = account("comparison-viewer@example.com", "viewer")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Comparison study", owner_id=viewer_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    create_completed_comparison_run(
        session_factory, experiment.id, "model-a", passed=True
    )
    create_completed_comparison_run(
        session_factory, experiment.id, "model-b", passed=False
    )

    response = request(
        "GET",
        f"/api/v1/experiments/{experiment_id}/comparison",
        viewer_id,
    )

    assert response.status_code == 200
    result = response.json()
    assert result["model_count"] == 2
    assert result["model_comparison"][0]["model_name"] == "model-a"
    assert result["model_comparison"][0]["accuracy_percentage"] == 100.0
    assert result["model_comparison"][1]["accuracy_percentage"] == 0.0


def test_researcher_cannot_compare_another_users_experiment(api, session_factory):
    account, request = api
    owner_id = account("comparison-owner-two@example.com", "researcher")
    other_id = account("comparison-other@example.com", "researcher")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Private comparison", owner_id=owner_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    response = request(
        "GET",
        f"/api/v1/experiments/{experiment_id}/comparison",
        other_id,
    )

    assert response.status_code == 404


def test_comparison_requires_two_completed_runs(api, session_factory):
    account, request = api
    researcher_id = account("comparison-single@example.com", "researcher")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Single run study", owner_id=researcher_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    create_completed_comparison_run(
        session_factory, experiment.id, "model-a", passed=True
    )

    response = request(
        "GET",
        f"/api/v1/experiments/{experiment_id}/comparison",
        researcher_id,
    )

    assert response.status_code == 422
    assert "two" in response.json()["detail"].lower()


def test_viewer_can_export_experiment_comparison_report(api, session_factory):
    account, request = api
    viewer_id = account("report-viewer@example.com", "viewer")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Export study", owner_id=viewer_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    create_completed_comparison_run(
        session_factory, experiment.id, "model-a", passed=True
    )
    create_completed_comparison_run(
        session_factory, experiment.id, "model-b", passed=False
    )

    response = request(
        "GET",
        f"/api/v1/experiments/{experiment_id}/comparison/report",
        viewer_id,
    )

    assert response.status_code == 200
    report = response.json()
    assert report["schema_version"] == "1.0"
    assert report["report_type"] == "persisted_experiment_comparison"
    assert report["experiment"]["id"] == experiment_id
    assert report["experiment"]["name"] == "Export study"
    assert report["comparison"]["model_count"] == 2
    assert report["persistence"]["completed_runs"] == 2
    assert report["generated_at_utc"]


def test_comparison_report_requires_authentication(api, session_factory):
    _, request = api

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment("Protected report")
        experiment_id = str(experiment.id)
        session.commit()

    response = request(
        "GET",
        f"/api/v1/experiments/{experiment_id}/comparison/report",
    )

    assert response.status_code == 401


def test_researcher_cannot_export_another_users_comparison_report(api, session_factory):
    account, request = api
    owner_id = account("report-owner@example.com", "researcher")
    other_id = account("report-other@example.com", "researcher")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Private report", owner_id=owner_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    response = request(
        "GET",
        f"/api/v1/experiments/{experiment_id}/comparison/report",
        other_id,
    )

    assert response.status_code == 404


def test_comparison_report_requires_two_completed_runs(api, session_factory):
    account, request = api
    researcher_id = account("report-single@example.com", "researcher")

    with session_factory() as session:
        experiment = ExperimentRepository(session).create_experiment(
            "Incomplete report", owner_id=researcher_id
        )
        experiment_id = str(experiment.id)
        session.commit()

    create_completed_comparison_run(session_factory, experiment.id, "model-a")

    response = request(
        "GET",
        f"/api/v1/experiments/{experiment_id}/comparison/report",
        researcher_id,
    )

    assert response.status_code == 422
