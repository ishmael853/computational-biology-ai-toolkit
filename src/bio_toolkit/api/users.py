from pydantic import EmailStr, TypeAdapter, ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from bio_toolkit.api.security import hash_password
from bio_toolkit.persistence.models import User

VALID_ROLES = frozenset({"admin", "researcher", "viewer"})
_email_adapter = TypeAdapter(EmailStr)


def normalize_email(email: str) -> str:
    try:
        validated = _email_adapter.validate_python(email.strip())
    except ValidationError as exc:
        raise ValueError("A valid email address is required.") from exc
    return str(validated).casefold()


def create_user(
    session: Session,
    email: str,
    password: str,
    *,
    role: str = "viewer",
) -> User:
    normalized_email = normalize_email(email)

    if role not in VALID_ROLES:
        raise ValueError("Invalid user role.")
    if len(password) < 12 or len(password) > 256:
        raise ValueError("Password must contain between 12 and 256 characters.")

    existing = session.scalar(select(User).where(User.email == normalized_email))
    if existing is not None:
        raise ValueError("An account with this email already exists.")

    user = User(
        email=normalized_email,
        password_hash=hash_password(password),
        role=role,
    )
    try:
        with session.begin_nested():
            session.add(user)
            session.flush()
    except IntegrityError as exc:
        raise ValueError("An account with this email already exists.") from exc

    return user
