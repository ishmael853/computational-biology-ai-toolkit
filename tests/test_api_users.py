import pytest

from bio_toolkit.api.security import verify_password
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


def test_create_user_normalizes_email_and_hashes_password(session_factory):
    password = "Strong-Test-Password-123!"
    with session_factory() as session:
        user = create_user(session, "  Researcher@Example.com ", password)
        session.commit()

        assert user.email == "researcher@example.com"
        assert user.role == "viewer"
        assert user.is_active
        assert user.password_hash != password
        assert verify_password(password, user.password_hash)


def test_create_user_rejects_duplicate_email(session_factory):
    with session_factory() as session:
        create_user(session, "researcher@example.com", "Strong-Password-123!")
        session.commit()

        with pytest.raises(ValueError, match="already exists"):
            create_user(session, "RESEARCHER@example.com", "Another-Password-123!")


def test_create_user_rejects_invalid_email(session_factory):
    with session_factory() as session:
        with pytest.raises(ValueError, match="valid email"):
            create_user(session, "not-an-email", "Strong-Password-123!")


@pytest.mark.parametrize(
    "password",
    ["short", "x" * 257],
)
def test_create_user_rejects_invalid_password(session_factory, password):
    with session_factory() as session:
        with pytest.raises(ValueError, match="12 and 256"):
            create_user(session, "researcher@example.com", password)


def test_create_user_rejects_invalid_role(session_factory):
    with session_factory() as session:
        with pytest.raises(ValueError, match="Invalid user role"):
            create_user(
                session,
                "researcher@example.com",
                "Strong-Password-123!",
                role="superadmin",
            )


def test_create_user_allows_explicit_provisioned_role(session_factory):
    with session_factory() as session:
        user = create_user(
            session,
            "admin@example.com",
            "Strong-Admin-Password-123!",
            role="admin",
        )
        session.commit()

        assert user.role == "admin"


def test_duplicate_user_preserves_unrelated_pending_changes(session_factory):
    with session_factory() as session:
        create_user(session, "researcher@example.com", "Strong-Password-123!")
        session.commit()

        from bio_toolkit.persistence.models import Experiment

        experiment = Experiment(name="Pending experiment")
        session.add(experiment)

        with pytest.raises(ValueError, match="already exists"):
            create_user(
                session,
                "RESEARCHER@example.com",
                "Another-Password-123!",
            )

        session.commit()
        assert session.get(Experiment, experiment.id) is not None
