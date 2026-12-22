from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text


def test_migration_upgrade_and_downgrade(tmp_path, monkeypatch):
    database_path = tmp_path / "migration_test.db"
    database_url = f"sqlite:///{database_path.as_posix()}"

    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv("DATABASE_URL", database_url)

    project_root = Path(__file__).resolve().parents[1]
    alembic_config = Config(str(project_root / "alembic.ini"))

    command.upgrade(alembic_config, "head")

    engine = create_engine(database_url)
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())

        assert {"experiments", "experiment_runs", "alembic_version"} <= tables
    finally:
        engine.dispose()

    command.downgrade(alembic_config, "base")

    engine = create_engine(database_url)
    try:
        tables = set(inspect(engine).get_table_names())

        assert "experiments" not in tables
        assert "experiment_runs" not in tables
        assert "alembic_version" in tables
        with engine.connect() as connection:
            assert (
                connection.execute(
                    text("SELECT COUNT(*) FROM alembic_version")
                ).scalar_one()
                == 0
            )
    finally:
        engine.dispose()
