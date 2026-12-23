from datetime import UTC, datetime, timedelta
from uuid import uuid4

import jwt
import pytest

from bio_toolkit.api.security import (
    AuthSettings,
    create_access_token,
    decode_access_token,
    hash_password,
    load_auth_settings,
    verify_password,
)


@pytest.fixture
def auth_settings() -> AuthSettings:
    return AuthSettings(
        secret_key="test-secret-key-that-is-at-least-32-bytes",
        issuer="test-issuer",
        audience="test-audience",
        access_token_minutes=15,
    )


def test_password_hash_and_verification() -> None:
    password_hash = hash_password("Strong-Test-Password-123!")

    assert password_hash.startswith("$argon2id$")
    assert verify_password("Strong-Test-Password-123!", password_hash)
    assert not verify_password("Wrong-Password", password_hash)


def test_password_verification_rejects_malformed_hash() -> None:
    assert not verify_password("password", "not-a-valid-hash")


def test_access_token_round_trip(auth_settings: AuthSettings) -> None:
    user_id = uuid4()
    token = create_access_token(user_id, auth_settings)

    assert decode_access_token(token, auth_settings) == user_id


def test_access_token_rejects_invalid_signature(
    auth_settings: AuthSettings,
) -> None:
    token = create_access_token(uuid4(), auth_settings)
    altered_settings = AuthSettings(
        secret_key="different-secret-key-that-is-32-bytes",
        issuer=auth_settings.issuer,
        audience=auth_settings.audience,
        access_token_minutes=15,
    )

    with pytest.raises(jwt.InvalidTokenError):
        decode_access_token(token, altered_settings)


def test_access_token_rejects_expired_token(
    auth_settings: AuthSettings,
) -> None:
    now = datetime.now(UTC)
    token = jwt.encode(
        {
            "sub": str(uuid4()),
            "iss": auth_settings.issuer,
            "aud": auth_settings.audience,
            "iat": now - timedelta(minutes=10),
            "exp": now - timedelta(minutes=5),
            "type": "access",
        },
        auth_settings.secret_key,
        algorithm="HS256",
    )

    with pytest.raises(jwt.ExpiredSignatureError):
        decode_access_token(token, auth_settings)


def test_auth_settings_require_strong_secret(monkeypatch) -> None:
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)

    with pytest.raises(ValueError, match="at least 32 bytes"):
        load_auth_settings()


def test_auth_settings_reject_invalid_token_lifetime(monkeypatch) -> None:
    monkeypatch.setenv("JWT_SECRET_KEY", "s" * 40)
    monkeypatch.setenv("JWT_ACCESS_TOKEN_MINUTES", "120")

    with pytest.raises(ValueError, match="between 1 and 60"):
        load_auth_settings()
