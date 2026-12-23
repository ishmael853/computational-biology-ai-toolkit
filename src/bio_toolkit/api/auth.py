from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from bio_toolkit.api.dependencies import get_current_user, get_db_session
from bio_toolkit.api.schemas import (
    CurrentUserResponse,
    LoginRequest,
    TokenResponse,
)
from bio_toolkit.api.security import (
    create_access_token,
    load_auth_settings,
    verify_password,
)
from bio_toolkit.persistence.models import User

router = APIRouter(prefix="/api/v1/auth", tags=["authentication"])


@router.post("/token", response_model=TokenResponse)
def login(
    request: LoginRequest,
    session: Session = Depends(get_db_session),
) -> TokenResponse:
    credentials = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid email or password.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    user = session.scalar(
        select(User).where(User.email == str(request.email).casefold())
    )
    if user is None or not user.is_active:
        raise credentials

    if not verify_password(
        request.password.get_secret_value(),
        user.password_hash,
    ):
        raise credentials

    settings = load_auth_settings()
    token = create_access_token(user.id, settings)

    return TokenResponse(
        access_token=token,
        expires_in=settings.access_token_minutes * 60,
    )


@router.get("/me", response_model=CurrentUserResponse)
def current_user(
    user: User = Depends(get_current_user),
) -> CurrentUserResponse:
    return CurrentUserResponse(
        id=str(user.id),
        email=user.email,
        role=user.role,
        is_active=user.is_active,
    )
