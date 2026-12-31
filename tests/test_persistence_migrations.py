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

        assert {
            "experiments",
            "experiment_runs",
            "worker_instances",
            "alembic_version",
        } <= tables

        worker_columns = {
            column["name"] for column in inspector.get_columns("worker_instances")
        }
        assert worker_columns == {
            "instance_id",
            "worker_id",
            "status",
            "started_at",
            "last_heartbeat_at",
            "current_run_id",
            "last_completed_at",
            "last_error",
            "updated_at",
        }

        constraints = inspector.get_check_constraints("worker_instances")
        assert "ck_worker_instances_status" in {
            constraint["name"] for constraint in constraints
        }

        indexes = {index["name"] for index in inspector.get_indexes("worker_instances")}
        assert indexes == {
            "ix_worker_instances_heartbeat",
            "ix_worker_instances_worker_id",
        }
    finally:
        engine.dispose()

    command.downgrade(alembic_config, "base")

    engine = create_engine(database_url)
    try:
        tables = set(inspect(engine).get_table_names())

        assert "experiments" not in tables
        assert "experiment_runs" not in tables
        assert "worker_instances" not in tables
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


def test_failed_upgrade_does_not_leave_partial_schema(tmp_path, monkeypatch):
    import pytest
    from alembic.operations import Operations

    database_path = tmp_path / "failed_migration.db"
    database_url = f"sqlite:///{database_path.as_posix()}"

    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv("DATABASE_URL", database_url)

    project_root = Path(__file__).resolve().parents[1]
    alembic_config = Config(str(project_root / "alembic.ini"))

    original_create_table = Operations.create_table
    calls = 0

    def fail_on_second_table(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("Simulated migration failure.")
        return original_create_table(self, *args, **kwargs)

    monkeypatch.setattr(Operations, "create_table", fail_on_second_table)

    with pytest.raises(RuntimeError, match="Simulated migration failure"):
        command.upgrade(alembic_config, "head")

    engine = create_engine(database_url)
    try:
        tables = set(inspect(engine).get_table_names())
        assert "experiments" not in tables
        assert "experiment_runs" not in tables
    finally:
        engine.dispose()

    monkeypatch.setattr(Operations, "create_table", original_create_table)
    command.upgrade(alembic_config, "head")

    engine = create_engine(database_url)
    try:
        tables = set(inspect(engine).get_table_names())
        assert {"experiments", "experiment_runs", "alembic_version"} <= tables
    finally:
        engine.dispose()


def test_ownership_migration_preserves_legacy_experiments(tmp_path, monkeypatch):
    database_path = tmp_path / "legacy_experiments.db"
    database_url = f"sqlite:///{database_path.as_posix()}"

    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv("DATABASE_URL", database_url)

    project_root = Path(__file__).resolve().parents[1]
    alembic_config = Config(str(project_root / "alembic.ini"))

    command.upgrade(alembic_config, "8a2faad050f0")

    engine = create_engine(database_url)
    experiment_id = "12345678-1234-5678-1234-567812345678"

    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    """
                    INSERT INTO experiments (
                        id, name, description, configuration,
                        created_at, updated_at
                    )
                    VALUES (
                        :id, :name, :description, :configuration,
                        :created_at, :updated_at
                    )
                    """
                ),
                {
                    "id": experiment_id,
                    "name": "Legacy experiment",
                    "description": "Created before API ownership.",
                    "configuration": "{}",
                    "created_at": "2026-12-01 10:00:00",
                    "updated_at": "2026-12-01 10:00:00",
                },
            )
    finally:
        engine.dispose()

    command.upgrade(alembic_config, "head")

    engine = create_engine(database_url)
    try:
        inspector = inspect(engine)
        columns = {column["name"] for column in inspector.get_columns("experiments")}
        foreign_keys = inspector.get_foreign_keys("experiments")
        indexes = {index["name"] for index in inspector.get_indexes("experiments")}

        assert "owner_id" in columns
        assert "ix_experiments_owner_id" in indexes
        assert any(
            foreign_key["referred_table"] == "users"
            and foreign_key["options"].get("ondelete") == "RESTRICT"
            for foreign_key in foreign_keys
        )

        with engine.connect() as connection:
            experiment = (
                connection.execute(
                    text(
                        """
                    SELECT name, description, owner_id
                    FROM experiments
                    WHERE id = :id
                    """
                    ),
                    {"id": experiment_id},
                )
                .mappings()
                .one()
            )

        assert experiment["name"] == "Legacy experiment"
        assert experiment["description"] == "Created before API ownership."
        assert experiment["owner_id"] is None
    finally:
        engine.dispose()
