import os
from collections.abc import Iterator
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, delete, func, inspect, select, text, update
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from bio_toolkit.persistence.config import load_database_settings
from bio_toolkit.persistence.database import (
    create_database_engine,
    create_session_factory,
)
from bio_toolkit.persistence.models import Experiment, ExperimentRun
from bio_toolkit.persistence.repository import ExperimentRepository

POSTGRESQL_URL = os.getenv("TEST_POSTGRESQL_URL", "").strip()

pytestmark = pytest.mark.skipif(
    not POSTGRESQL_URL,
    reason="Set TEST_POSTGRESQL_URL to run PostgreSQL integration tests.",
)


@pytest.fixture(scope="module")
def pg_engine() -> Iterator[Engine]:
    url = make_url(POSTGRESQL_URL)
    if (
        url.drivername != "postgresql+psycopg"
        or not url.host
        or not url.username
        or not url.database
        or not url.database.endswith("_test")
    ):
        raise ValueError(
            "TEST_POSTGRESQL_URL must target a PostgreSQL database "
            "whose name ends with '_test'."
        )

    environment = {
        "APP_ENV": "testing",
        "DATABASE_URL": POSTGRESQL_URL,
    }
    root = Path(__file__).resolve().parents[1]
    alembic_config = Config(str(root / "alembic.ini"))

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("APP_ENV", "testing")
        patch.setenv("DATABASE_URL", POSTGRESQL_URL)
        command.upgrade(alembic_config, "head")

    engine = create_database_engine(load_database_settings(environ=environment))
    yield engine
    engine.dispose()


@pytest.fixture
def pg_session_factory(pg_engine: Engine) -> sessionmaker[Session]:
    return create_session_factory(pg_engine)


@pytest.fixture
def pg_experiment_ids(pg_engine: Engine) -> Iterator[list[UUID]]:
    created_ids: list[UUID] = []
    yield created_ids
    if created_ids:
        with pg_engine.begin() as connection:
            connection.execute(delete(Experiment).where(Experiment.id.in_(created_ids)))


@pytest.fixture
def pg_session(
    pg_session_factory: sessionmaker[Session],
    pg_experiment_ids: list[UUID],
) -> Iterator[Session]:
    session = pg_session_factory()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


def create_tracked_experiment(
    session: Session,
    tracked_ids: list[UUID],
) -> Experiment:
    experiment = ExperimentRepository(session).create_experiment(
        name="PostgreSQL integration test",
        configuration={"pipeline": {"steps": ["validate", "benchmark"]}},
    )
    tracked_ids.append(experiment.id)
    return experiment


def test_postgresql_migrations_and_json_uuid_round_trip(
    pg_engine: Engine,
    pg_session: Session,
    pg_session_factory: sessionmaker[Session],
    pg_experiment_ids: list[UUID],
) -> None:
    assert {"experiments", "experiment_runs"}.issubset(
        set(inspect(pg_engine).get_table_names())
    )

    experiment = create_tracked_experiment(pg_session, pg_experiment_ids)
    repository = ExperimentRepository(pg_session)
    run = repository.create_run(
        experiment_id=experiment.id,
        provider="test-provider",
        model_name="test-model",
        configuration_snapshot={"temperature": 0.2, "options": {"seed": 42}},
    )
    repository.transition_run(run.id, "running")
    repository.transition_run(
        run.id,
        "completed",
        report={"metrics": {"accuracy": 0.97}, "labels": ["A", "B"]},
        execution_metadata={"runtime": "postgresql"},
        duration_seconds=1.25,
    )
    pg_session.commit()

    with pg_session_factory() as verification_session:
        saved_experiment = verification_session.get(Experiment, experiment.id)
        saved_run = verification_session.get(ExperimentRun, run.id)
        assert saved_experiment is not None
        assert saved_run is not None
        assert isinstance(saved_experiment.id, UUID)
        assert saved_experiment.configuration["pipeline"]["steps"] == [
            "validate",
            "benchmark",
        ]
        assert saved_run.status == "completed"
        assert saved_run.configuration_snapshot["options"]["seed"] == 42
        assert saved_run.report is not None
        assert saved_run.report["metrics"]["accuracy"] == 0.97
        assert saved_run.execution_metadata["runtime"] == "postgresql"


def test_postgresql_rejects_invalid_run_status(
    pg_session: Session,
    pg_experiment_ids: list[UUID],
) -> None:
    experiment = create_tracked_experiment(pg_session, pg_experiment_ids)
    run = ExperimentRepository(pg_session).create_run(
        experiment.id,
        provider="test-provider",
        model_name="test-model",
    )
    pg_session.commit()

    with pytest.raises(IntegrityError):
        pg_session.execute(
            update(ExperimentRun)
            .where(ExperimentRun.id == run.id)
            .values(status="invalid-status")
        )
        pg_session.commit()

    pg_session.rollback()


def test_postgresql_foreign_key_cascade_deletes_runs(
    pg_session: Session,
    pg_experiment_ids: list[UUID],
) -> None:
    experiment = create_tracked_experiment(pg_session, pg_experiment_ids)
    run = ExperimentRepository(pg_session).create_run(
        experiment.id,
        provider="test-provider",
        model_name="test-model",
    )
    pg_session.commit()

    pg_session.execute(delete(Experiment).where(Experiment.id == experiment.id))
    pg_session.commit()

    remaining = pg_session.scalar(
        select(func.count())
        .select_from(ExperimentRun)
        .where(ExperimentRun.id == run.id)
    )
    assert remaining == 0


def test_postgresql_transaction_rollback_removes_new_records(
    pg_session: Session,
    pg_experiment_ids: list[UUID],
) -> None:
    experiment = create_tracked_experiment(pg_session, pg_experiment_ids)
    run = ExperimentRepository(pg_session).create_run(
        experiment.id,
        provider="test-provider",
        model_name="test-model",
    )
    pg_session.rollback()

    assert pg_session.get(Experiment, experiment.id) is None
    assert pg_session.get(ExperimentRun, run.id) is None


def test_postgresql_completed_report_is_immutable(
    pg_session: Session,
    pg_experiment_ids: list[UUID],
) -> None:
    experiment = create_tracked_experiment(pg_session, pg_experiment_ids)
    repository = ExperimentRepository(pg_session)
    run = repository.create_run(
        experiment.id,
        provider="test-provider",
        model_name="test-model",
    )
    repository.transition_run(run.id, "running")
    repository.transition_run(
        run.id,
        "completed",
        report={"result": "original"},
    )
    pg_session.commit()

    saved_run = pg_session.get(ExperimentRun, run.id)
    assert saved_run is not None
    saved_run.report = {"result": "modified"}

    with pytest.raises(ValueError, match="immutable"):
        pg_session.flush()

    pg_session.rollback()


def test_postgresql_stale_recovery_skips_runs_locked_by_another_worker(
    pg_session_factory: sessionmaker[Session],
    pg_experiment_ids: list[UUID],
) -> None:
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import select

    cutoff = datetime.now(UTC)
    expired_time = cutoff - timedelta(hours=2)

    with pg_session_factory() as setup_session:
        experiment = create_tracked_experiment(setup_session, pg_experiment_ids)
        repository = ExperimentRepository(setup_session)
        locked_run = repository.create_run(
            experiment.id,
            provider="test-provider",
            model_name="locked-model",
        )
        available_run = repository.create_run(
            experiment.id,
            provider="test-provider",
            model_name="available-model",
        )
        repository.transition_run(locked_run.id, "running")
        repository.transition_run(available_run.id, "running")
        locked_run.lease_expires_at = expired_time
        available_run.lease_expires_at = expired_time
        locked_run_id = locked_run.id
        available_run_id = available_run.id
        setup_session.commit()

    with (
        pg_session_factory() as locking_session,
        pg_session_factory() as recovery_session,
    ):
        locked_record = locking_session.scalar(
            select(ExperimentRun)
            .where(ExperimentRun.id == locked_run_id)
            .with_for_update()
        )
        assert locked_record is not None

        recovered = ExperimentRepository(recovery_session).recover_stale_runs(
            cutoff=cutoff
        )

        assert [run.id for run in recovered] == [available_run_id]
        assert recovered[0].status == "pending"
        recovery_session.commit()
        locking_session.rollback()

    with pg_session_factory() as verification_session:
        locked_record = verification_session.get(ExperimentRun, locked_run_id)
        available_record = verification_session.get(ExperimentRun, available_run_id)
        assert locked_record is not None
        assert available_record is not None
        assert locked_record.status == "running"
        assert available_record.status == "pending"
        assert available_record.lease_expires_at is None


def test_postgresql_claim_skips_runs_locked_by_another_worker(
    pg_session_factory: sessionmaker[Session],
    pg_experiment_ids: list[UUID],
) -> None:
    from datetime import UTC, datetime, timedelta

    cutoff = datetime.now(UTC) + timedelta(seconds=1)

    with pg_session_factory() as setup_session:
        experiment = create_tracked_experiment(setup_session, pg_experiment_ids)
        repository = ExperimentRepository(setup_session)
        locked_run = repository.create_run(
            experiment.id, "test-provider", "locked-model"
        )
        available_run = repository.create_run(
            experiment.id, "test-provider", "available-model"
        )
        locked_run_id = locked_run.id
        available_run_id = available_run.id
        setup_session.commit()

    with (
        pg_session_factory() as locking_session,
        pg_session_factory() as claiming_session,
    ):
        locked_record = locking_session.get(ExperimentRun, locked_run_id)
        assert locked_record is not None
        locking_session.execute(
            select(ExperimentRun.id)
            .where(ExperimentRun.id == locked_run_id)
            .with_for_update()
        )

        claimed = ExperimentRepository(claiming_session).claim_next_run(
            worker_id="postgres-worker",
            now=cutoff,
        )

        assert claimed is not None
        assert claimed.id == available_run_id
        assert claimed.status == "running"
        assert claimed.worker_id == "postgres-worker"
        claiming_session.commit()
        locking_session.rollback()

    with pg_session_factory() as verification_session:
        locked_record = verification_session.get(ExperimentRun, locked_run_id)
        available_record = verification_session.get(ExperimentRun, available_run_id)
        assert locked_record is not None
        assert available_record is not None
        assert locked_record.status == "pending"
        assert available_record.status == "running"


def test_postgresql_failed_migration_rolls_back_and_can_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from alembic.operations import Operations
    from alembic.script import ScriptDirectory

    base_url = make_url(POSTGRESQL_URL)
    schema = f"migration_recovery_{uuid4().hex}"

    admin_engine = create_engine(base_url)
    isolated_engine: Engine | None = None

    try:
        with admin_engine.begin() as connection:
            connection.exec_driver_sql(f'CREATE SCHEMA "{schema}"')

        isolated_url = base_url.update_query_dict(
            {"options": f"-csearch_path={schema}"}
        )

        environment = {
            "APP_ENV": "testing",
            "DATABASE_URL": isolated_url.render_as_string(hide_password=False),
        }

        root = Path(__file__).resolve().parents[1]
        alembic_config = Config(str(root / "alembic.ini"))

        original_create_table = Operations.create_table
        calls = 0

        def fail_on_second_table(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("Simulated PostgreSQL migration failure.")
            return original_create_table(self, *args, **kwargs)

        isolated_engine = create_database_engine(
            load_database_settings(environ=environment)
        )

        with monkeypatch.context() as patch:
            patch.setenv("APP_ENV", "testing")
            patch.setenv("DATABASE_URL", environment["DATABASE_URL"])
            patch.setattr(Operations, "create_table", fail_on_second_table)

            with pytest.raises(
                RuntimeError,
                match="Simulated PostgreSQL migration failure",
            ):
                command.upgrade(alembic_config, "head")

        tables = set(inspect(isolated_engine).get_table_names())
        assert "experiments" not in tables
        assert "experiment_runs" not in tables
        assert "alembic_version" not in tables

        with monkeypatch.context() as patch:
            patch.setenv("APP_ENV", "testing")
            patch.setenv("DATABASE_URL", environment["DATABASE_URL"])
            command.upgrade(alembic_config, "head")

        tables = set(inspect(isolated_engine).get_table_names())
        assert {
            "experiments",
            "experiment_runs",
            "users",
            "alembic_version",
        }.issubset(tables)

        with isolated_engine.connect() as connection:
            revision: str = connection.execute(
                text("SELECT version_num FROM alembic_version")
            ).scalar_one()

        assert (
            revision == ScriptDirectory.from_config(alembic_config).get_current_head()
        )

    finally:
        if isolated_engine is not None:
            isolated_engine.dispose()

        try:
            with admin_engine.begin() as connection:
                connection.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        finally:
            admin_engine.dispose()
