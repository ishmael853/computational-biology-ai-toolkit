import asyncio

import httpx
import pytest

from bio_toolkit.api.app import create_app
from bio_toolkit.api.users import create_user
from bio_toolkit.persistence.config import load_database_settings
from bio_toolkit.persistence.database import (
    create_database_engine,
    create_session_factory,
)
from bio_toolkit.persistence.models import Base


@pytest.fixture
def session_factory():
    engine = create_database_engine(load_database_settings({"APP_ENV": "testing"}))
    Base.metadata.create_all(engine)
    yield create_session_factory(engine)
    engine.dispose()


def request_api(app, method: str, path: str, **kwargs) -> httpx.Response:
    async def make_request() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(make_request())


def test_login_and_authenticated_identity(session_factory, monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-that-is-at-least-32-bytes")
    password = "Strong-Researcher-Password-123!"
    with session_factory() as session:
        user = create_user(session, "researcher@example.com", password)
        user_id = str(user.id)
        session.commit()

    app = create_app(session_factory)
    login = request_api(
        app,
        "POST",
        "/api/v1/auth/token",
        json={"email": "RESEARCHER@example.com", "password": password},
    )

    assert login.status_code == 200
    token_data = login.json()
    assert token_data["token_type"] == "bearer"
    assert token_data["expires_in"] == 900
    assert token_data["access_token"]

    identity = request_api(
        app,
        "GET",
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {token_data['access_token']}"},
    )

    assert identity.status_code == 200
    assert identity.json()["id"] == user_id
    assert identity.json()["email"] == "researcher@example.com"
    assert identity.json()["role"] == "viewer"
    assert identity.json()["is_active"] is True


def test_login_rejects_invalid_password(session_factory, monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-that-is-at-least-32-bytes")
    with session_factory() as session:
        create_user(session, "researcher@example.com", "Strong-Password-123!")
        session.commit()

    response = request_api(
        create_app(session_factory),
        "POST",
        "/api/v1/auth/token",
        json={
            "email": "researcher@example.com",
            "password": "Wrong-Password-123!",
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid email or password."


def test_login_rejects_inactive_user(session_factory, monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-that-is-at-least-32-bytes")
    with session_factory() as session:
        user = create_user(
            session,
            "inactive@example.com",
            "Strong-Password-123!",
        )
        user.is_active = False
        session.commit()

    response = request_api(
        create_app(session_factory),
        "POST",
        "/api/v1/auth/token",
        json={
            "email": "inactive@example.com",
            "password": "Strong-Password-123!",
        },
    )

    assert response.status_code == 401


def test_current_user_rejects_missing_token(session_factory):
    response = request_api(
        create_app(session_factory),
        "GET",
        "/api/v1/auth/me",
    )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
