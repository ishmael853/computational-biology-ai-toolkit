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

    def request(method, path, user_id=None, **kwargs):
        if user_id is not None:
            kwargs.setdefault("headers", {}).update(
                {"Authorization": f"Bearer {create_access_token(user_id, settings)}"}
            )

        async def make_request():
            transport = httpx.ASGITransport(app=create_app(session_factory))
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                return await client.request(method, path, **kwargs)

        return asyncio.run(make_request())

    return account, request


def test_worker_endpoints_require_authentication(api):
    _, request = api

    workers = request("GET", "/api/v1/admin/workers")
    queue = request("GET", "/api/v1/admin/workers/queue")

    assert workers.status_code == 401
    assert queue.status_code == 401


@pytest.mark.parametrize("role", ["researcher", "viewer"])
def test_worker_endpoints_reject_non_admin_roles(api, role):
    account, request = api
    user_id = account(f"{role}@example.com", role)

    workers = request("GET", "/api/v1/admin/workers", user_id)
    queue = request("GET", "/api/v1/admin/workers/queue", user_id)

    assert workers.status_code == 403
    assert queue.status_code == 403


def test_admin_can_list_workers_with_dynamic_staleness_and_pagination(
    api, session_factory
):
    account, request = api
    admin_id = account("admin@example.com", "admin")
    now = datetime.now(UTC)

    with session_factory() as session:
        repository = ExperimentRepository(session)

        repository.register_worker(
            "stale-worker", "worker-a", now=now - timedelta(minutes=10)
        )
        repository.register_worker("active-worker", "worker-b", now=now)
        repository.register_worker(
            "stopped-worker", "worker-c", now=now - timedelta(minutes=5)
        )
        repository.update_worker_status(
            "stopped-worker", "stopped", now=now - timedelta(minutes=5)
        )
        session.commit()

    response = request(
        "GET",
        "/api/v1/admin/workers?stale_after_seconds=30",
        admin_id,
    )

    assert response.status_code == 200
    workers = {item["instance_id"]: item for item in response.json()}
    assert workers["stale-worker"]["status"] == "starting"
    assert workers["stale-worker"]["is_stale"] is True
    assert workers["active-worker"]["is_stale"] is False
    assert workers["stopped-worker"]["status"] == "stopped"
    assert workers["stopped-worker"]["is_stale"] is False

    page = request(
        "GET",
        "/api/v1/admin/workers?limit=1&offset=2",
        admin_id,
    )
    assert page.status_code == 200
    assert len(page.json()) == 1
    assert page.json()[0]["instance_id"] == "stale-worker"


@pytest.mark.parametrize(
    "query",
    [
        "?limit=0",
        "?limit=501",
        "?offset=-1",
        "?stale_after_seconds=0",
        "?stale_after_seconds=3601",
    ],
)
def test_worker_list_rejects_invalid_pagination_and_stale_threshold(api, query):
    account, request = api
    admin_id = account("admin-validation@example.com", "admin")

    response = request("GET", f"/api/v1/admin/workers{query}", admin_id)

    assert response.status_code == 422


def test_admin_can_read_queue_metrics(api, session_factory):
    account, request = api
    admin_id = account("queue-admin@example.com", "admin")

    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Queue metrics test")

        for index, status in enumerate(
            ("pending", "running", "completed", "failed", "cancelled", "completed")
        ):
            run = repository.create_run(
                experiment.id,
                "gemini",
                f"test-model-{index}",
            )
            run.status = status

        session.commit()

    response = request("GET", "/api/v1/admin/workers/queue", admin_id)

    assert response.status_code == 200
    assert response.json() == {
        "pending": 1,
        "running": 1,
        "completed": 2,
        "failed": 1,
        "cancelled": 1,
        "total": 6,
    }


def test_empty_queue_metrics_return_zero_counts(api):
    account, request = api
    admin_id = account("empty-queue-admin@example.com", "admin")

    response = request("GET", "/api/v1/admin/workers/queue", admin_id)

    assert response.status_code == 200
    assert response.json() == {
        "pending": 0,
        "running": 0,
        "completed": 0,
        "failed": 0,
        "cancelled": 0,
        "total": 0,
    }
