from bio_toolkit.api import create_admin
from bio_toolkit.api.security import verify_password
from bio_toolkit.api.users import create_user
from bio_toolkit.persistence.config import load_database_settings
from bio_toolkit.persistence.database import (
    create_database_engine,
    create_session_factory,
)
from bio_toolkit.persistence.models import Base, User


def prepare_database(tmp_path, monkeypatch):
    database_path = tmp_path / "admin.db"
    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv(
        "DATABASE_URL",
        f"sqlite:///{database_path.as_posix()}",
    )
    engine = create_database_engine(load_database_settings())
    Base.metadata.create_all(engine)
    engine.dispose()
    return database_path


def test_creates_admin_with_confirmed_password(tmp_path, monkeypatch):
    prepare_database(tmp_path, monkeypatch)
    monkeypatch.setattr("builtins.input", lambda _: "admin@example.com")
    passwords = iter(["Strong-Admin-Password-123!", "Strong-Admin-Password-123!"])
    monkeypatch.setattr(create_admin, "getpass", lambda _: next(passwords))

    assert create_admin.main() == 0

    settings = load_database_settings()
    engine = create_database_engine(settings)
    try:
        with create_session_factory(engine)() as session:
            user = session.query(User).filter_by(email="admin@example.com").one()
            assert user.role == "admin"
            assert verify_password(
                "Strong-Admin-Password-123!",
                user.password_hash,
            )
    finally:
        engine.dispose()


def test_rejects_password_confirmation_mismatch(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "admin@example.com")
    passwords = iter(["Strong-Admin-Password-123!", "Different-Password-123!"])
    monkeypatch.setattr(create_admin, "getpass", lambda _: next(passwords))

    assert create_admin.main() == 1
    assert "passwords do not match" in capsys.readouterr().out


def test_rejects_duplicate_admin_email(tmp_path, monkeypatch, capsys):
    prepare_database(tmp_path, monkeypatch)
    engine = create_database_engine(load_database_settings())
    try:
        with create_session_factory(engine)() as session:
            create_user(
                session,
                "admin@example.com",
                "Existing-Admin-Password-123!",
                role="admin",
            )
            session.commit()
    finally:
        engine.dispose()

    monkeypatch.setattr("builtins.input", lambda _: "admin@example.com")
    passwords = iter(["Strong-Admin-Password-123!", "Strong-Admin-Password-123!"])
    monkeypatch.setattr(create_admin, "getpass", lambda _: next(passwords))

    assert create_admin.main() == 1
    assert "already exists" in capsys.readouterr().out


def test_handles_database_error_and_disposes_engine(monkeypatch, capsys):
    class FakeEngine:
        disposed = False

        def dispose(self):
            self.disposed = True

    engine = FakeEngine()
    passwords = iter(["Strong-Admin-Password-123!", "Strong-Admin-Password-123!"])
    monkeypatch.setattr("builtins.input", lambda _: "admin@example.com")
    monkeypatch.setattr(create_admin, "getpass", lambda _: next(passwords))
    monkeypatch.setattr(create_admin, "load_database_settings", lambda: object())
    monkeypatch.setattr(create_admin, "create_database_engine", lambda _: engine)

    def fail_session_factory(_):
        raise create_admin.SQLAlchemyError("database unavailable")

    monkeypatch.setattr(create_admin, "create_session_factory", fail_session_factory)

    assert create_admin.main() == 1
    assert engine.disposed
    assert "database operation failed" in capsys.readouterr().out


def test_handles_database_configuration_error(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "admin@example.com")
    passwords = iter(["Strong-Admin-Password-123!", "Strong-Admin-Password-123!"])
    monkeypatch.setattr(create_admin, "getpass", lambda _: next(passwords))
    monkeypatch.setattr(
        create_admin,
        "load_database_settings",
        lambda: (_ for _ in ()).throw(ValueError("invalid database configuration")),
    )

    assert create_admin.main() == 1
    assert "invalid database configuration" in capsys.readouterr().out


def test_handles_terminal_input_error(monkeypatch, capsys):
    def fail_getpass(_):
        raise OSError("terminal unavailable")

    monkeypatch.setattr("builtins.input", lambda _: "admin@example.com")
    monkeypatch.setattr(create_admin, "getpass", fail_getpass)

    assert create_admin.main() == 1
    assert "terminal unavailable" in capsys.readouterr().out
