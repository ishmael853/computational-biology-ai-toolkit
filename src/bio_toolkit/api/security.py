import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

import jwt
from pwdlib import PasswordHash, exceptions

_password_hasher = PasswordHash.recommended()
_ALGORITHM = "HS256"
_DEFAULT_ISSUER = "computational-biology-ai-toolkit"
_DEFAULT_AUDIENCE = "computational-biology-ai-toolkit-api"


@dataclass(frozen=True)
class AuthSettings:
    secret_key: str
    issuer: str
    audience: str
    access_token_minutes: int


def load_auth_settings() -> AuthSettings:
    secret = os.environ.get("JWT_SECRET_KEY", "")
    if len(secret.encode("utf-8")) < 32:
        raise ValueError("JWT_SECRET_KEY must contain at least 32 bytes.")

    try:
        minutes = int(os.environ.get("JWT_ACCESS_TOKEN_MINUTES", "15"))
    except ValueError as exc:
        raise ValueError("JWT_ACCESS_TOKEN_MINUTES must be an integer.") from exc

    if not 1 <= minutes <= 60:
        raise ValueError("JWT_ACCESS_TOKEN_MINUTES must be between 1 and 60.")

    return AuthSettings(
        secret_key=secret,
        issuer=os.environ.get("JWT_ISSUER", _DEFAULT_ISSUER),
        audience=os.environ.get("JWT_AUDIENCE", _DEFAULT_AUDIENCE),
        access_token_minutes=minutes,
    )


def hash_password(password: str) -> str:
    return _password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return _password_hasher.verify(password, password_hash)
    except (
        ValueError,
        TypeError,
        exceptions.UnknownHashError,
        exceptions.HashVerificationError,
    ):
        return False


def create_access_token(user_id: UUID, settings: AuthSettings) -> str:
    now = datetime.now(UTC)
    payload = {
        "sub": str(user_id),
        "iss": settings.issuer,
        "aud": settings.audience,
        "iat": now,
        "exp": now + timedelta(minutes=settings.access_token_minutes),
        "type": "access",
    }
    return jwt.encode(payload, settings.secret_key, algorithm=_ALGORITHM)


def decode_access_token(token: str, settings: AuthSettings) -> UUID:
    payload = jwt.decode(
        token,
        settings.secret_key,
        algorithms=[_ALGORITHM],
        issuer=settings.issuer,
        audience=settings.audience,
        options={"require": ["sub", "iss", "aud", "iat", "exp"]},
    )
    if payload.get("type") != "access":
        raise jwt.InvalidTokenError("Invalid token type.")

    try:
        return UUID(payload["sub"])
    except (ValueError, TypeError, KeyError) as exc:
        raise jwt.InvalidTokenError("Invalid token subject.") from exc
