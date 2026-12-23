import sqlite3
from pathlib import Path

from alembic import command
from alembic.config import Config

from bio_toolkit.persistence.config import load_database_settings
from bio_toolkit.persistence.database import (
    create_database_engine,
    create_session_factory,
)
from bio_toolkit.persistence.models import Base
from bio_toolkit.persistence.repository import ExperimentRepository


def test_sqlite_backup_restore_preserves_experiment_history(tmp_path):
    source_path = tmp_path / "source.db"
    backup_path = tmp_path / "backup.db"
    restored_path = tmp_path / "restored.db"

    database_url = f"sqlite:///{source_path.as_posix()}"
    settings = load_database_settings(
        {"APP_ENV": "testing", "DATABASE_URL": database_url}
    )
    engine = create_database_engine(settings)
    Base.metadata.create_all(engine)

    try:
        with create_session_factory(engine)() as session:
            repository = ExperimentRepository(session)
            experiment = repository.create_experiment("Backup recovery verification")
            run = repository.create_run(experiment.id, "ollama", "model-backup")
            repository.transition_run(run.id, "running")
            repository.transition_run(
                run.id,
                "completed",
                report={"accuracy": 0.98},
            )
            experiment_id = experiment.id
            run_id = run.id
            session.commit()
    finally:
        engine.dispose()

    source = sqlite3.connect(source_path)
    backup = sqlite3.connect(backup_path)
    try:
        source.backup(backup)
        backup.commit()
        assert backup.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert backup.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        backup.close()
        source.close()

    backup = sqlite3.connect(backup_path)
    restored = sqlite3.connect(restored_path)
    try:
        backup.backup(restored)
        restored.commit()
        assert restored.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert restored.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        restored.close()
        backup.close()

    restored_settings = load_database_settings(
        {
            "APP_ENV": "testing",
            "DATABASE_URL": f"sqlite:///{restored_path.as_posix()}",
        }
    )
    restored_engine = create_database_engine(restored_settings)

    try:
        with create_session_factory(restored_engine)() as session:
            repository = ExperimentRepository(session)
            stored_experiment = repository.get_experiment(experiment_id)
            stored_run = repository.get_run(run_id)

            assert stored_experiment is not None
            assert stored_experiment.name == "Backup recovery verification"
            assert stored_run is not None
            assert stored_run.status == "completed"
            assert stored_run.report == {"accuracy": 0.98}
    finally:
        restored_engine.dispose()


def test_restored_database_passes_alembic_schema_check(tmp_path, monkeypatch):
    source_path = tmp_path / "migration_source.db"
    restored_path = tmp_path / "migration_restored.db"

    project_root = Path(__file__).resolve().parents[1]
    alembic_config = Config(str(project_root / "alembic.ini"))

    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv(
        "DATABASE_URL",
        f"sqlite:///{source_path.as_posix()}",
    )

    command.upgrade(alembic_config, "head")

    backup_path = tmp_path / "migration_backup.db"
    source = sqlite3.connect(source_path)
    backup = sqlite3.connect(backup_path)
    try:
        source.backup(backup)
        backup.commit()
    finally:
        backup.close()
        source.close()

    backup = sqlite3.connect(backup_path)
    restored = sqlite3.connect(restored_path)
    try:
        backup.backup(restored)
        restored.commit()
    finally:
        restored.close()
        backup.close()

    monkeypatch.setenv(
        "DATABASE_URL",
        f"sqlite:///{restored_path.as_posix()}",
    )

    command.check(alembic_config)
