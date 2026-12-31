from datetime import UTC, datetime
from time import monotonic, sleep
from uuid import uuid4

import pytest

from bio_toolkit.persistence.config import load_database_settings
from bio_toolkit.persistence.database import (
    create_database_engine,
    create_session_factory,
)
from bio_toolkit.persistence.models import Base
from bio_toolkit.persistence.repository import ExperimentRepository
from bio_toolkit.worker_monitor import WorkerMonitor


@pytest.fixture
def session_factory(tmp_path):
    database_path = tmp_path / "worker-monitor.db"
    engine = create_database_engine(
        load_database_settings(
            {
                "APP_ENV": "testing",
                "DATABASE_URL": f"sqlite:///{database_path.as_posix()}",
            }
        )
    )
    Base.metadata.create_all(engine)
    yield create_session_factory(engine)
    engine.dispose()


def read_worker(session_factory, instance_id: str):
    with session_factory() as session:
        workers = ExperimentRepository(session).list_workers()
        return next(
            (worker for worker in workers if worker.instance_id == instance_id), None
        )


def test_monitor_registers_worker_and_stops_cleanly(session_factory):
    monitor = WorkerMonitor(
        session_factory,
        "monitor-test-worker",
        heartbeat_interval_seconds=60,
        instance_id="monitor-test-instance",
    )

    monitor.start()
    worker = read_worker(session_factory, monitor.instance_id)
    assert worker is not None
    assert worker.worker_id == "monitor-test-worker"
    assert worker.status == "idle"
    assert worker.current_run_id is None

    monitor.stop()

    worker = read_worker(session_factory, monitor.instance_id)
    assert worker is not None
    assert worker.status == "stopped"
    assert not monitor._thread.is_alive()


def test_heartbeat_preserves_worker_lifecycle_fields(session_factory):
    monitor = WorkerMonitor(
        session_factory,
        "heartbeat-test-worker",
        heartbeat_interval_seconds=0.02,
        instance_id="heartbeat-test-instance",
    )
    run_id = uuid4()
    completed_at = datetime.now(UTC)

    monitor.start()
    try:
        monitor.set_status(
            "busy",
            current_run_id=run_id,
            last_completed_at=completed_at,
            last_error="previous attempt failed",
        )
        before = read_worker(session_factory, monitor.instance_id)
        assert before is not None

        deadline = monotonic() + 2
        after = before
        while monotonic() < deadline:
            sleep(0.02)
            after = read_worker(session_factory, monitor.instance_id)
            if (
                after is not None
                and after.last_heartbeat_at != before.last_heartbeat_at
            ):
                break

        assert after is not None
        assert after.last_heartbeat_at != before.last_heartbeat_at
        assert after.status == "busy"
        assert after.current_run_id == run_id
        assert after.last_completed_at is not None
        assert after.last_completed_at.replace(tzinfo=UTC) == completed_at
        assert after.last_error == "previous attempt failed"
    finally:
        monitor.stop()


@pytest.mark.parametrize("interval", [0, -1, True, "1", None])
def test_monitor_rejects_invalid_heartbeat_interval(session_factory, interval):
    with pytest.raises(ValueError, match="heartbeat_interval_seconds"):
        WorkerMonitor(session_factory, "invalid-interval-worker", interval)


def test_monitor_cleans_up_when_initial_status_update_fails(
    session_factory,
    monkeypatch,
):
    monitor = WorkerMonitor(
        session_factory,
        "monitor-start-error-worker",
        heartbeat_interval_seconds=60,
        instance_id="monitor-start-error-instance",
    )

    def failing_update(status, **kwargs):
        raise RuntimeError("simulated initial status update failure")

    monkeypatch.setattr(monitor, "_update_status", failing_update)

    with pytest.raises(RuntimeError, match="simulated initial status update failure"):
        monitor.start()

    assert not monitor._thread.is_alive()
    assert not monitor._started
    assert monitor._stop_event.is_set()


def test_monitor_rejects_starting_twice(session_factory):
    monitor = WorkerMonitor(
        session_factory,
        "double-start-worker",
        heartbeat_interval_seconds=60,
        instance_id="double-start-instance",
    )
    monitor.start()
    try:
        with pytest.raises(RuntimeError, match="already been started"):
            monitor.start()
    finally:
        monitor.stop()


def test_monitor_status_preserves_and_clears_last_error(session_factory):
    monitor = WorkerMonitor(
        session_factory,
        "monitor-error-worker",
        heartbeat_interval_seconds=60,
        instance_id="monitor-error-instance",
    )
    monitor.start()
    try:
        monitor.set_status("busy", last_error="previous diagnostic")
        monitor.set_status("idle")
        worker = read_worker(session_factory, monitor.instance_id)
        assert worker is not None
        assert worker.last_error == "previous diagnostic"

        monitor.set_status("idle", last_error=None)
        worker = read_worker(session_factory, monitor.instance_id)
        assert worker is not None
        assert worker.last_error is None
    finally:
        monitor.stop()


def test_monitor_stop_cleans_up_when_stopping_update_fails(
    session_factory,
    monkeypatch,
):
    monitor = WorkerMonitor(
        session_factory,
        "monitor-stop-error-worker",
        heartbeat_interval_seconds=60,
        instance_id="monitor-stop-error-instance",
    )
    monitor.start()

    original_update = monitor._update_status
    attempted_statuses = []

    def failing_update(status, **kwargs):
        attempted_statuses.append(status)
        if status == "stopping":
            raise RuntimeError("simulated stopping update failure")
        original_update(status, **kwargs)

    monkeypatch.setattr(monitor, "_update_status", failing_update)

    with pytest.raises(RuntimeError, match="simulated stopping update failure"):
        monitor.stop()

    assert attempted_statuses == ["stopping", "stopped"]
    assert not monitor._thread.is_alive()
    assert not monitor._started

    worker = read_worker(session_factory, monitor.instance_id)
    assert worker is not None
    assert worker.status == "stopped"


def test_stopped_monitor_cannot_be_restarted(session_factory):
    monitor = WorkerMonitor(
        session_factory,
        "single-use-worker",
        heartbeat_interval_seconds=60,
        instance_id="single-use-instance",
    )

    monitor.start()
    monitor.stop()

    with pytest.raises(RuntimeError, match="can only be started once"):
        monitor.start()

    worker = read_worker(session_factory, monitor.instance_id)
    assert worker is not None
    assert worker.status == "stopped"

    with session_factory() as session:
        workers = ExperimentRepository(session).list_workers()
        assert sum(item.instance_id == monitor.instance_id for item in workers) == 1
