import asyncio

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
