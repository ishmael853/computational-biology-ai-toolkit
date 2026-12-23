import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import jwt
import pytest
from fastapi import Depends, FastAPI

from bio_toolkit.api.dependencies import require_roles
from bio_toolkit.api.security import create_access_token, load_auth_settings
from bio_toolkit.api.users import create_user
from bio_toolkit.persistence.config import load_database_settings
from bio_toolkit.persistence.database import (
    create_database_engine,
    create_session_factory,
)
from bio_toolkit.persistence.models import Base, User


@pytest.fixture
def session_factory():
    engine = create_database_engine(load_database_settings({"APP_ENV": "testing"}))
    Base.metadata.create_all(engine)
    yield create_session_factory(engine)
    engine.dispose()


def request_api(app: FastAPI, token: str) -> httpx.Response:
    async def make_request() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.get(
                "/research",
                headers={"Authorization": f"Bearer {token}"},
            )

    return asyncio.run(make_request())


@pytest.mark.parametrize(
    ("role", "expected_status"),
    [("admin", 200), ("researcher", 200), ("viewer", 403)],
)
def test_research_role_permissions(
    session_factory,
    monkeypatch,
    role: str,
    expected_status: int,
):
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-that-is-at-least-32-bytes")

    with session_factory() as session:
        user = create_user(
            session,
            f"{role}@example.com",
            "Strong-Password-123!",
            role=role,
        )
        session.commit()
        user_id = user.id

    app = FastAPI()
    app.state.session_factory = session_factory

    @app.get("/research")
    def research_resource(
        user: User = Depends(require_roles("admin", "researcher")),
    ) -> dict[str, str]:
        return {"role": user.role}

    token = create_access_token(user_id, load_auth_settings())
    response = request_api(app, token)

    assert response.status_code == expected_status
    if expected_status == 200:
        assert response.json()["role"] == role
    else:
        assert response.json()["detail"] == "Insufficient permissions."


def test_rejects_invalid_token(session_factory, monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-that-is-at-least-32-bytes")
    app = FastAPI()
    app.state.session_factory = session_factory

    @app.get("/research")
    def research_resource(
        user: User = Depends(require_roles("admin", "researcher")),
    ) -> dict[str, str]:
        return {"role": user.role}

    response = request_api(app, "invalid.token.value")

    assert response.status_code == 401


def test_rejects_expired_token(session_factory, monkeypatch):
    secret = "test-secret-key-that-is-at-least-32-bytes"
    monkeypatch.setenv("JWT_SECRET_KEY", secret)
    settings = load_auth_settings()
    now = datetime.now(UTC)
    token = jwt.encode(
        {
            "sub": str(uuid4()),
            "iss": settings.issuer,
            "aud": settings.audience,
            "iat": now - timedelta(minutes=10),
            "exp": now - timedelta(minutes=5),
            "type": "access",
        },
        secret,
        algorithm="HS256",
    )

    app = FastAPI()
    app.state.session_factory = session_factory

    @app.get("/research")
    def research_resource(
        user: User = Depends(require_roles("admin", "researcher")),
    ) -> dict[str, str]:
        return {"role": user.role}

    response = request_api(app, token)

    assert response.status_code == 401


def test_rejects_deactivated_user_token(session_factory, monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-that-is-at-least-32-bytes")

    with session_factory() as session:
        user = create_user(
            session,
            "deactivated@example.com",
            "Strong-Password-123!",
            role="researcher",
        )
        session.commit()
        token = create_access_token(user.id, load_auth_settings())
        user.is_active = False
        session.commit()

    app = FastAPI()
    app.state.session_factory = session_factory

    @app.get("/research")
    def research_resource(
        user: User = Depends(require_roles("admin", "researcher")),
    ) -> dict[str, str]:
        return {"role": user.role}

    response = request_api(app, token)

    assert response.status_code == 401


def test_rejects_unknown_role_configuration():
    with pytest.raises(ValueError, match="valid user role"):
        require_roles("superuser")


def test_missing_database_session_returns_503(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-that-is-at-least-32-bytes")
    app = FastAPI()

    @app.get("/research")
    def research_resource(
        user: User = Depends(require_roles("admin", "researcher")),
    ) -> dict[str, str]:
        return {"role": user.role}

    token = create_access_token(uuid4(), load_auth_settings())
    response = request_api(app, token)

    assert response.status_code == 503
    assert response.json()["detail"] == "Database service is unavailable."
