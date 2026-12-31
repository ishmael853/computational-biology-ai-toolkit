import pytest

from bio_toolkit.persistence.config import (
    DEFAULT_DATABASE_URL,
    TEST_DATABASE_URL,
    load_database_settings,
)


def test_development_uses_local_sqlite_default():
    settings = load_database_settings({"APP_ENV": "development"})
    assert (
        settings.database_url.render_as_string(hide_password=True)
        == DEFAULT_DATABASE_URL
    )


def test_testing_uses_in_memory_sqlite_default():
    settings = load_database_settings({"APP_ENV": "testing"})
    assert (
        settings.database_url.render_as_string(hide_password=True) == TEST_DATABASE_URL
    )


def test_production_requires_explicit_database_url():
    with pytest.raises(ValueError, match="explicitly configured"):
        load_database_settings({"APP_ENV": "production"})


def test_production_rejects_sqlite():
    with pytest.raises(ValueError, match="not supported in production"):
        load_database_settings(
            {"APP_ENV": "production", "DATABASE_URL": "sqlite:///prod.db"}
        )


def test_accepts_postgresql_psycopg_url():
    settings = load_database_settings(
        {
            "APP_ENV": "production",
            "DATABASE_URL": "postgresql+psycopg://user:secret@db.example.com:5432/experiments",
        }
    )
    assert settings.database_url.drivername == "postgresql+psycopg"
    assert settings.database_url.host == "db.example.com"
    assert settings.database_url.database == "experiments"
    assert settings.database_url.username == "user"


@pytest.mark.parametrize(
    "url",
    [
        "postgresql+psycopg:///experiments",
        "postgresql+psycopg://user@/experiments",
        "postgresql+psycopg://user@db.example.com",
    ],
)
def test_rejects_incomplete_postgresql_urls(url):
    with pytest.raises(ValueError, match="requires a username, host, and database"):
        load_database_settings({"APP_ENV": "development", "DATABASE_URL": url})


@pytest.mark.parametrize("environment", ["", "staging", "production-like"])
def test_rejects_unsupported_environments(environment):
    with pytest.raises(ValueError, match="APP_ENV must be"):
        load_database_settings({"APP_ENV": environment})


@pytest.mark.parametrize(
    "url",
    [
        "not a url",
        "mysql://user:secret@localhost/db",
    ],
)
def test_rejects_unsupported_or_invalid_database_urls(url):
    with pytest.raises(ValueError):
        load_database_settings({"APP_ENV": "development", "DATABASE_URL": url})


@pytest.mark.parametrize(
    "scheme",
    ["postgresql://", "postgres://"],
)
def test_normalizes_standard_postgresql_urls(scheme):
    settings = load_database_settings(
        {
            "APP_ENV": "production",
            "DATABASE_URL": f"{scheme}user:secret@db.example.com:5432/experiments",
        }
    )
    assert settings.database_url.drivername == "postgresql+psycopg"
    assert settings.database_url.host == "db.example.com"
    assert settings.database_url.database == "experiments"
