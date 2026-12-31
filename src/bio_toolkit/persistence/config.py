import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError

DEFAULT_DATABASE_URL = "sqlite:///./bio_toolkit.db"
TEST_DATABASE_URL = "sqlite://"
SUPPORTED_ENVIRONMENTS = {"development", "testing", "production"}


@dataclass(frozen=True)
class DatabaseSettings:
    environment: str
    database_url: URL


def load_database_settings(
    environ: Mapping[str, str] | None = None,
    env_file: str | Path | None = None,
) -> DatabaseSettings:
    if environ is None:
        load_dotenv(dotenv_path=env_file, override=False)
        environ = os.environ

    environment = environ.get("APP_ENV", "development").strip().lower()
    if environment not in SUPPORTED_ENVIRONMENTS:
        raise ValueError("APP_ENV must be development, testing, or production.")

    raw_url = environ.get("DATABASE_URL", "").strip()
    if not raw_url:
        if environment == "production":
            raise ValueError(
                "DATABASE_URL must be explicitly configured in production."
            )
        raw_url = (
            TEST_DATABASE_URL if environment == "testing" else DEFAULT_DATABASE_URL
        )

    if raw_url.startswith("postgres://"):
        raw_url = "postgresql+psycopg://" + raw_url.removeprefix("postgres://")
    elif raw_url.startswith("postgresql://"):
        raw_url = "postgresql+psycopg://" + raw_url.removeprefix("postgresql://")

    try:
        database_url = make_url(raw_url)
    except (ArgumentError, TypeError, ValueError) as exc:
        raise ValueError(
            "DATABASE_URL must be a valid SQLAlchemy database URL."
        ) from exc

    if database_url.drivername == "sqlite":
        if environment == "production":
            raise ValueError(
                "SQLite is not supported in production; configure PostgreSQL."
            )
    elif database_url.drivername == "postgresql+psycopg":
        if (
            not database_url.host
            or not database_url.database
            or not database_url.username
        ):
            raise ValueError(
                "PostgreSQL DATABASE_URL requires a username, host, and database."
            )
    else:
        raise ValueError("DATABASE_URL must use sqlite or postgresql+psycopg.")

    return DatabaseSettings(environment=environment, database_url=database_url)
