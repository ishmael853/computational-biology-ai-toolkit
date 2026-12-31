from types import SimpleNamespace
from typing import Any

import pytest

from bio_toolkit import worker as worker_module
from bio_toolkit.persistence.config import load_database_settings
from bio_toolkit.persistence.database import (
    create_database_engine,
    create_session_factory,
)
from bio_toolkit.persistence.models import Base
from bio_toolkit.persistence.repository import ExperimentRepository
from bio_toolkit.worker import ExperimentWorker


@pytest.fixture
def session_factory():
    engine = create_database_engine(load_database_settings({"APP_ENV": "testing"}))
    Base.metadata.create_all(engine)
    yield create_session_factory(engine)
    engine.dispose()


def create_queued_run(session_factory, max_attempts: int = 3, provider: str = "ollama"):
    with session_factory() as session:
        repository = ExperimentRepository(session)
        experiment = repository.create_experiment("Worker test")
        run = repository.create_run(
            experiment.id,
            provider,
            "test-model",
            max_attempts=max_attempts,
        )
        run_id = run.id
        session.commit()
    return run_id


def read_run(session_factory, run_id):
    with session_factory() as session:
        return ExperimentRepository(session).get_run(run_id)


def successful_runner(**kwargs: Any) -> dict[str, Any]:
    callback = kwargs["progress_callback"]
    callback(0, 15)
    return {
        "summary": {"passed": 15, "failed": 0},
        "execution": {"provider_errors": []},
    }


class RecordingMonitor:
    def __init__(self):
        self.calls: list[dict[str, Any]] = []

    def set_status(
        self,
        status: str,
        current_run_id=None,
        **kwargs: Any,
    ) -> None:
        self.calls.append(
            {
                "status": status,
                "current_run_id": current_run_id,
                **kwargs,
            }
        )


def test_worker_completes_a_queued_run(session_factory):
    run_id = create_queued_run(session_factory)
    monitor = RecordingMonitor()
    worker = ExperimentWorker(
        session_factory,
        "worker-success",
        provider_factory=lambda _: object(),
        benchmark_runner=successful_runner,
        monitor=monitor,
    )

    assert worker.run_once() == "completed"

    assert len(monitor.calls) == 3
    assert monitor.calls[0]["status"] == "busy"
    assert monitor.calls[0]["current_run_id"] == run_id
    assert monitor.calls[1]["status"] == "busy"
    assert monitor.calls[1]["current_run_id"] == run_id
    assert monitor.calls[1]["last_completed_at"] is not None
    assert monitor.calls[1]["last_error"] is None
    assert monitor.calls[2]["status"] == "idle"
    assert monitor.calls[2]["current_run_id"] is None
    assert "last_completed_at" not in monitor.calls[2]
    assert "last_error" not in monitor.calls[2]

    run = read_run(session_factory, run_id)
    assert run is not None
    assert run.status == "completed"
    assert run.attempt_count == 1
    assert run.report == {
        "summary": {"passed": 15, "failed": 0},
        "execution": {"provider_errors": []},
    }
    assert run.worker_id is None
    assert run.lease_expires_at is None
    assert run.execution_metadata["worker_id"] == "worker-success"


@pytest.mark.parametrize(
    ("provider", "expected_timeout"),
    [("gemini", 37), ("ollama", 23)],
)
def test_worker_uses_provider_specific_timeout(
    session_factory, monkeypatch, provider, expected_timeout
):
    run_id = create_queued_run(session_factory, provider=provider)
    monkeypatch.setattr(
        worker_module,
        "settings",
        SimpleNamespace(gemini_timeout=37, ollama_timeout=23),
    )
    captured = {}

    def capturing_runner(**kwargs):
        captured["timeout"] = kwargs["timeout"]
        return successful_runner(**kwargs)

    worker = ExperimentWorker(
        session_factory,
        f"worker-{provider}-timeout",
        provider_factory=lambda _: object(),
        benchmark_runner=capturing_runner,
    )

    assert worker.run_once() == "completed"
    assert captured["timeout"] == expected_timeout
    assert read_run(session_factory, run_id).status == "completed"


def test_worker_returns_none_when_queue_is_empty(session_factory):
    worker = ExperimentWorker(
        session_factory,
        "worker-empty",
        provider_factory=lambda _: object(),
        benchmark_runner=successful_runner,
    )

    assert worker.run_once() is None


def test_worker_retries_provider_errors(session_factory):
    run_id = create_queued_run(session_factory, max_attempts=2)
    monitor = RecordingMonitor()

    def failing_runner(**kwargs: Any) -> dict[str, Any]:
        kwargs["progress_callback"](0, 15)
        return {
            "execution": {
                "provider_errors": [
                    {"case_id": "DNA001", "error_type": "AIProviderError"}
                ]
            }
        }

    worker = ExperimentWorker(
        session_factory,
        "worker-retry",
        retry_base_seconds=0,
        retry_max_seconds=0,
        provider_factory=lambda _: object(),
        benchmark_runner=failing_runner,
        monitor=monitor,
    )

    assert worker.run_once() == "pending"

    assert len(monitor.calls) == 2
    assert monitor.calls[0]["status"] == "busy"
    assert "last_completed_at" not in monitor.calls[0]
    assert "last_error" not in monitor.calls[0]
    assert monitor.calls[1]["status"] == "idle"

    run = read_run(session_factory, run_id)
    assert run is not None
    assert run.status == "pending"
    assert run.attempt_count == 1
    assert run.execution_metadata["retry_reason"] == "execution_failure"
    assert run.execution_metadata["provider_errors"] == 1
    assert "attempt_duration_seconds" in run.execution_metadata


def test_worker_fails_after_provider_retry_limit(session_factory):
    run_id = create_queued_run(session_factory, max_attempts=1)
    monitor = RecordingMonitor()

    def failing_runner(**kwargs: Any) -> dict[str, Any]:
        kwargs["progress_callback"](0, 15)
        return {
            "execution": {
                "provider_errors": [
                    {"case_id": "DNA001", "error_type": "AIProviderError"}
                ]
            }
        }

    worker = ExperimentWorker(
        session_factory,
        "worker-exhausted",
        provider_factory=lambda _: object(),
        benchmark_runner=failing_runner,
        monitor=monitor,
    )

    assert worker.run_once() == "failed"

    assert len(monitor.calls) == 3
    assert monitor.calls[0]["status"] == "busy"
    assert monitor.calls[1]["status"] == "busy"
    assert monitor.calls[1]["current_run_id"] == run_id
    assert monitor.calls[1]["last_error"] == "Provider errors exhausted."
    assert "last_completed_at" not in monitor.calls[1]
    assert monitor.calls[2]["status"] == "idle"
    assert monitor.calls[2]["current_run_id"] is None
    assert "last_error" not in monitor.calls[2]

    run = read_run(session_factory, run_id)
    assert run is not None
    assert run.status == "failed"
    assert run.attempt_count == 1
    assert run.execution_metadata["failure_reason"] == "provider_errors_exhausted"


def test_worker_records_unexpected_execution_failure(session_factory):
    run_id = create_queued_run(session_factory)
    monitor = RecordingMonitor()

    def failing_runner(**kwargs: Any) -> dict[str, Any]:
        kwargs["progress_callback"](0, 15)
        raise RuntimeError("Sensitive internal detail")

    worker = ExperimentWorker(
        session_factory,
        "worker-error",
        provider_factory=lambda _: object(),
        benchmark_runner=failing_runner,
        monitor=monitor,
    )

    assert worker.run_once() == "failed"

    assert len(monitor.calls) == 3
    assert monitor.calls[0]["status"] == "busy"
    assert monitor.calls[1]["status"] == "busy"
    assert monitor.calls[1]["current_run_id"] == run_id
    assert monitor.calls[1]["last_error"] == (
        "RuntimeError: Experiment execution failed."
    )
    assert "Sensitive internal detail" not in str(monitor.calls)
    assert monitor.calls[2]["status"] == "idle"
    assert monitor.calls[2]["current_run_id"] is None
    assert "last_error" not in monitor.calls[2]

    run = read_run(session_factory, run_id)
    assert run is not None
    assert run.status == "failed"
    assert run.execution_metadata["failure_reason"] == "RuntimeError"
    assert run.execution_metadata["failure_message"] == ("Experiment execution failed.")
    assert "Sensitive internal detail" not in str(run.execution_metadata)


def test_worker_finalizes_cancellation_requested_during_execution(
    session_factory,
):
    run_id = create_queued_run(session_factory)

    def cancelling_runner(**kwargs: Any) -> dict[str, Any]:
        with session_factory() as session:
            repository = ExperimentRepository(session)
            repository.request_run_cancellation(run_id)
            session.commit()

        kwargs["progress_callback"](0, 15)
        pytest.fail("Cancellation callback should stop benchmark execution.")

    worker = ExperimentWorker(
        session_factory,
        "worker-cancel",
        provider_factory=lambda _: object(),
        benchmark_runner=cancelling_runner,
    )

    assert worker.run_once() == "cancelled"

    run = read_run(session_factory, run_id)
    assert run is not None
    assert run.status == "cancelled"
    assert run.cancel_requested_at is not None
    assert run.completed_at is not None
    assert run.execution_metadata["cancellation_reason"] == "requested"
    assert run.worker_id is None
    assert run.lease_expires_at is None


def test_worker_handles_lease_loss_during_cancellation_finalization(
    session_factory, monkeypatch
):
    run_id = create_queued_run(session_factory)

    def cancelling_runner(**kwargs: Any) -> dict[str, Any]:
        with session_factory() as session:
            repository = ExperimentRepository(session)
            repository.request_run_cancellation(run_id)
            session.commit()

        kwargs["progress_callback"](0, 15)
        pytest.fail("Cancellation callback should stop benchmark execution.")

    def lose_lease(*args: Any, **kwargs: Any) -> None:
        raise ValueError("Run is no longer owned by this worker.")

    monkeypatch.setattr(ExperimentRepository, "cancel_claimed_run", lose_lease)

    worker = ExperimentWorker(
        session_factory,
        "worker-cancel-lease-loss",
        provider_factory=lambda _: object(),
        benchmark_runner=cancelling_runner,
    )

    assert worker.run_once() == "lease_lost"

    run = read_run(session_factory, run_id)
    assert run is not None
    assert run.status == "running"
    assert run.cancel_requested_at is not None


@pytest.mark.parametrize(
    ("worker_id", "options", "message"),
    [
        ("", {}, "worker_id must be a non-empty string"),
        ("   ", {}, "worker_id must be a non-empty string"),
        ("w" * 101, {}, "worker_id must not exceed 100 characters"),
        ("worker", {"lease_seconds": True}, "lease_seconds must be a positive integer"),
        ("worker", {"lease_seconds": 0}, "lease_seconds must be a positive integer"),
        (
            "worker",
            {"retry_base_seconds": True},
            "retry_base_seconds must be a non-negative integer",
        ),
        (
            "worker",
            {"retry_base_seconds": -1},
            "retry_base_seconds must be a non-negative integer",
        ),
        (
            "worker",
            {"retry_max_seconds": True},
            "retry_max_seconds must be at least retry_base_seconds",
        ),
        (
            "worker",
            {"retry_base_seconds": 10, "retry_max_seconds": 5},
            "retry_max_seconds must be at least retry_base_seconds",
        ),
    ],
)
def test_worker_rejects_invalid_configuration(
    session_factory, worker_id, options, message
):
    with pytest.raises(ValueError, match=message):
        ExperimentWorker(session_factory, worker_id, **options)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("dataset_name", "Unknown dataset", "requested dataset is not available"),
        ("dataset_version", "999.0", "requested dataset version is not available"),
        (
            "prompt_version",
            "unsupported-prompt",
            "requested prompt version is not supported",
        ),
    ],
)
def test_worker_rejects_unsupported_run_configuration(
    session_factory, field, value, message
):
    run_id = create_queued_run(session_factory)

    with session_factory() as session:
        run = ExperimentRepository(session).get_run(run_id)
        assert run is not None
        setattr(run, field, value)
        session.commit()

    worker = ExperimentWorker(
        session_factory,
        "worker-invalid-config",
        provider_factory=lambda _: pytest.fail("Provider must not be created."),
        benchmark_runner=lambda **kwargs: pytest.fail("Benchmark must not execute."),
    )

    assert worker.run_once() == "failed"

    run = read_run(session_factory, run_id)
    assert run is not None
    assert run.status == "failed"
    assert run.execution_metadata["failure_reason"] == "ValueError"
    assert run.execution_metadata["failure_message"] == "Experiment execution failed."


def test_worker_stops_execution_when_lease_is_lost(session_factory, monkeypatch):
    run_id = create_queued_run(session_factory)

    def lose_lease(*args: Any, **kwargs: Any) -> None:
        raise ValueError("Run is no longer owned by this worker.")

    def runner(**kwargs: Any) -> dict[str, Any]:
        kwargs["progress_callback"](0, 15)
        pytest.fail("Execution must stop after lease loss.")

    monkeypatch.setattr(ExperimentRepository, "renew_run_lease", lose_lease)

    worker = ExperimentWorker(
        session_factory,
        "worker-lease-lost",
        provider_factory=lambda _: object(),
        benchmark_runner=runner,
    )

    assert worker.run_once() == "lease_lost"

    run = read_run(session_factory, run_id)
    assert run is not None
    assert run.status == "running"
    assert run.worker_id == "worker-lease-lost"


def test_worker_finalizes_cancellation_after_execution_exception(session_factory):
    run_id = create_queued_run(session_factory)

    def failing_runner(**kwargs: Any) -> dict[str, Any]:
        with session_factory() as session:
            repository = ExperimentRepository(session)
            repository.request_run_cancellation(run_id)
            session.commit()
        raise RuntimeError("Execution interrupted by cancellation.")

    worker = ExperimentWorker(
        session_factory,
        "worker-cancel-exception",
        provider_factory=lambda _: object(),
        benchmark_runner=failing_runner,
    )

    assert worker.run_once() == "cancelled"

    run = read_run(session_factory, run_id)
    assert run is not None
    assert run.status == "cancelled"
    assert run.cancel_requested_at is not None
    assert run.completed_at is not None
    assert run.execution_metadata["cancellation_reason"] == "requested"
    assert run.worker_id is None
    assert run.lease_expires_at is None


def test_worker_returns_lease_lost_when_failure_finalization_loses_ownership(
    session_factory, monkeypatch
):
    run_id = create_queued_run(session_factory)

    def failing_runner(**kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("Simulated execution failure.")

    def lose_ownership(*args: Any, **kwargs: Any) -> None:
        raise ValueError("Run is no longer owned by this worker.")

    monkeypatch.setattr(ExperimentRepository, "fail_claimed_run", lose_ownership)

    worker = ExperimentWorker(
        session_factory,
        "worker-failure-lease-loss",
        provider_factory=lambda _: object(),
        benchmark_runner=failing_runner,
    )

    assert worker.run_once() == "lease_lost"

    run = read_run(session_factory, run_id)
    assert run is not None
    assert run.status == "running"
    assert run.worker_id == "worker-failure-lease-loss"
    assert run.cancel_requested_at is None
