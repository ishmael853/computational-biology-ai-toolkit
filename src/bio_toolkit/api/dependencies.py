from collections.abc import Callable, Generator
from uuid import UUID

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from bio_toolkit.api.security import decode_access_token, load_auth_settings
from bio_toolkit.persistence.models import User

_bearer_scheme = HTTPBearer(auto_error=False)


def get_db_session(request: Request) -> Generator[Session]:
    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is unavailable.",
        )

    with session_factory() as session:
        yield session


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    session: Session = Depends(get_db_session),
) -> User:
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing authentication credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise unauthorized

    try:
        settings = load_auth_settings()
        user_id: UUID = decode_access_token(credentials.credentials, settings)
    except ValueError, jwt.InvalidTokenError:
        raise unauthorized from None

    user = session.scalar(select(User).where(User.id == user_id))
    if user is None or not user.is_active:
        raise unauthorized

    return user


def require_roles(*roles: str) -> Callable:
    allowed_roles = frozenset(roles)
    if not allowed_roles or not allowed_roles.issubset(
        {"admin", "researcher", "viewer"}
    ):
        raise ValueError("At least one valid user role is required.")

    def role_dependency(
        user: User = Depends(get_current_user),
    ) -> User:
        if user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions.",
            )
        return user

    return role_dependency
