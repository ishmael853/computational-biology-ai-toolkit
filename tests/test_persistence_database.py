from sqlalchemy import text
from sqlalchemy.pool import StaticPool

from bio_toolkit.persistence.config import load_database_settings
from bio_toolkit.persistence.database import (
    create_database_engine,
    create_session_factory,
)


def test_creates_sqlite_engine():
    settings = load_database_settings({"APP_ENV": "testing"})
    engine = create_database_engine(settings)
    try:
        with engine.connect() as connection:
            assert connection.execute(text("SELECT 1")).scalar_one() == 1
    finally:
        engine.dispose()


def test_in_memory_sqlite_uses_static_pool():
    settings = load_database_settings({"APP_ENV": "testing"})
    engine = create_database_engine(settings)
    try:
        assert isinstance(engine.pool, StaticPool)
        with engine.connect() as connection:
            connection.execute(text("CREATE TABLE sample (id INTEGER PRIMARY KEY)"))
            connection.execute(text("INSERT INTO sample (id) VALUES (1)"))
            connection.commit()
        with engine.connect() as connection:
            assert connection.execute(text("SELECT id FROM sample")).scalar_one() == 1
    finally:
        engine.dispose()


def test_session_factory_creates_working_sessions():
    settings = load_database_settings({"APP_ENV": "testing"})
    engine = create_database_engine(settings)
    factory = create_session_factory(engine)
    try:
        with factory() as session:
            assert session.execute(text("SELECT 42")).scalar_one() == 42
    finally:
        engine.dispose()
