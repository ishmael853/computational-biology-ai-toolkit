import logging
from collections.abc import Callable
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

from sqlalchemy.orm import sessionmaker

from bio_toolkit.ai_benchmark_runner import (
    DEFAULT_PROMPT_VERSION,
    run_ai_benchmark,
)
from bio_toolkit.benchmark_dataset import load_evaluation_dataset
from bio_toolkit.config import settings
from bio_toolkit.persistence.repository import ExperimentRepository
from bio_toolkit.provider_factory import create_provider
from bio_toolkit.provider_interface import AIProvider
from bio_toolkit.worker_monitor import WorkerMonitor

logger = logging.getLogger(__name__)

ProviderFactory = Callable[[str], AIProvider]
BenchmarkRunner = Callable[..., dict[str, Any]]


class _CancellationRequested(Exception):
    """Signal cooperative cancellation from a benchmark progress callback."""


class _LeaseLost(Exception):
    """Signal that this worker no longer owns the run lease."""


class ExperimentWorker:
    """Execute queued experiment runs using database-backed worker leases."""

    def __init__(
        self,
        session_factory: sessionmaker,
        worker_id: str,
        lease_seconds: int = 300,
        retry_base_seconds: int = 5,
        retry_max_seconds: int = 300,
        provider_factory: ProviderFactory | None = None,
        benchmark_runner: BenchmarkRunner | None = None,
        monitor: WorkerMonitor | None = None,
    ) -> None:
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string.")
        if len(worker_id) > 100:
            raise ValueError("worker_id must not exceed 100 characters.")
        if (
            isinstance(lease_seconds, bool)
            or not isinstance(lease_seconds, int)
            or lease_seconds <= 0
        ):
            raise ValueError("lease_seconds must be a positive integer.")
        if (
            isinstance(retry_base_seconds, bool)
            or not isinstance(retry_base_seconds, int)
            or retry_base_seconds < 0
        ):
            raise ValueError("retry_base_seconds must be a non-negative integer.")
        if (
            isinstance(retry_max_seconds, bool)
            or not isinstance(retry_max_seconds, int)
            or retry_max_seconds < retry_base_seconds
        ):
            raise ValueError("retry_max_seconds must be at least retry_base_seconds.")

        self.session_factory = session_factory
        self.worker_id = worker_id
        self.lease_seconds = lease_seconds
        self.retry_base_seconds = retry_base_seconds
        self.retry_max_seconds = retry_max_seconds
        self.provider_factory = provider_factory or create_provider
        self.benchmark_runner = benchmark_runner or run_ai_benchmark
        self.monitor = monitor

    def _set_monitor_status(
        self, status: str, current_run_id=None, **monitor_kwargs: Any
    ) -> None:
        if self.monitor is None:
            return
        try:
            self.monitor.set_status(
                status,
                current_run_id=current_run_id,
                **monitor_kwargs,
            )
        except Exception:
            logger.exception(
                "Worker %s could not update monitoring status to %s.",
                self.worker_id,
                status,
            )

    def run_once(self) -> str | None:
        """Track worker status around one execution attempt."""
        try:
            return self._run_once()
        finally:
            self._set_monitor_status("idle")

    def _run_once(self) -> str | None:
        """Claim and execute one due run; return its resulting status."""
        with self.session_factory() as session:
            repository = ExperimentRepository(session)
            run = repository.claim_next_run(
                self.worker_id,
                lease_seconds=self.lease_seconds,
            )
            if run is None:
                session.rollback()
                return None

            run_id = run.id
            provider_name = run.provider
            model_name = run.model_name
            prompt_version = run.prompt_version or DEFAULT_PROMPT_VERSION
            attempt_count = run.attempt_count
            max_attempts = run.max_attempts
            dataset_name = run.dataset_name
            dataset_version = run.dataset_version
            session.commit()

        self._set_monitor_status("busy", current_run_id=run_id)
        started = perf_counter()
        metadata: dict[str, Any] = {
            "worker_id": self.worker_id,
            "attempt": attempt_count,
        }

        try:
            dataset = load_evaluation_dataset()
            actual_dataset_name = dataset["dataset_name"]
            actual_dataset_version = dataset["dataset_version"]

            if dataset_name is not None and dataset_name != actual_dataset_name:
                raise ValueError("The requested dataset is not available.")  # noqa: TRY301
            if (
                dataset_version is not None
                and dataset_version != actual_dataset_version
            ):
                raise ValueError("The requested dataset version is not available.")  # noqa: TRY301
            if prompt_version != DEFAULT_PROMPT_VERSION:
                raise ValueError("The requested prompt version is not supported.")  # noqa: TRY301

            provider = self.provider_factory(provider_name)

            def renew_lease(_: int, __: int) -> None:
                with self.session_factory() as session:
                    repository = ExperimentRepository(session)
                    try:
                        repository.renew_run_lease(
                            run_id,
                            self.worker_id,
                            lease_seconds=self.lease_seconds,
                        )
                        session.commit()
                    except ValueError as exc:
                        session.rollback()
                        with self.session_factory() as check_session:
                            current = ExperimentRepository(check_session).get_run(
                                run_id
                            )
                            if (
                                current is not None
                                and current.status == "running"
                                and current.cancel_requested_at is not None
                                and current.worker_id == self.worker_id
                            ):
                                raise _CancellationRequested from exc
                        raise _LeaseLost from exc

            report = self.benchmark_runner(
                provider=provider,
                model_name=model_name,
                timeout=(
                    settings.gemini_timeout
                    if provider_name == "gemini"
                    else settings.ollama_timeout
                ),
                prompt_version=prompt_version,
                progress_callback=renew_lease,
            )

            provider_errors = report.get("execution", {}).get("provider_errors", [])
            metadata.update(
                {
                    "dataset_name": actual_dataset_name,
                    "dataset_version": actual_dataset_version,
                    "prompt_version": prompt_version,
                    "provider_errors": len(provider_errors),
                }
            )

            with self.session_factory() as session:
                repository = ExperimentRepository(session)
                if provider_errors and attempt_count < max_attempts:
                    metadata["attempt_duration_seconds"] = perf_counter() - started
                    delay = min(
                        self.retry_base_seconds * (2 ** (attempt_count - 1)),
                        self.retry_max_seconds,
                    )
                    run = repository.retry_claimed_run(
                        run_id,
                        self.worker_id,
                        retry_delay_seconds=delay,
                        execution_metadata=metadata,
                    )
                elif provider_errors:
                    run = repository.fail_claimed_run(
                        run_id,
                        self.worker_id,
                        execution_metadata={
                            **metadata,
                            "failure_reason": "provider_errors_exhausted",
                        },
                        duration_seconds=perf_counter() - started,
                    )
                else:
                    run = repository.complete_claimed_run(
                        run_id,
                        self.worker_id,
                        report=report,
                        execution_metadata=metadata,
                        duration_seconds=perf_counter() - started,
                    )
                session.commit()
                if run.status == "completed":
                    self._set_monitor_status(
                        "busy",
                        current_run_id=run_id,
                        last_completed_at=datetime.now(UTC),
                        last_error=None,
                    )
                elif run.status == "failed":
                    self._set_monitor_status(
                        "busy",
                        current_run_id=run_id,
                        last_error="Provider errors exhausted.",
                    )
                return run.status

        except _CancellationRequested:
            with self.session_factory() as session:
                repository = ExperimentRepository(session)
                try:
                    run = repository.cancel_claimed_run(
                        run_id,
                        self.worker_id,
                        execution_metadata={
                            **metadata,
                            "cancellation_reason": "requested",
                        },
                        duration_seconds=perf_counter() - started,
                    )
                    session.commit()
                except ValueError:
                    session.rollback()
                    logger.warning(
                        "Worker %s lost the lease while cancelling run %s.",
                        self.worker_id,
                        run_id,
                    )
                    return "lease_lost"
                else:
                    return run.status

        except _LeaseLost:
            logger.warning(
                "Worker %s lost the lease for run %s.", self.worker_id, run_id
            )
            return "lease_lost"

        except Exception as exc:
            logger.exception("Worker %s failed run %s.", self.worker_id, run_id)
            with self.session_factory() as session:
                repository = ExperimentRepository(session)
                try:
                    run = repository.fail_claimed_run(
                        run_id,
                        self.worker_id,
                        execution_metadata={
                            **metadata,
                            "failure_reason": type(exc).__name__,
                            "failure_message": "Experiment execution failed.",
                        },
                        duration_seconds=perf_counter() - started,
                    )
                    session.commit()
                except ValueError:
                    session.rollback()
                    current = repository.get_run(run_id)
                    if (
                        current is not None
                        and current.status == "running"
                        and current.cancel_requested_at is not None
                        and current.worker_id == self.worker_id
                    ):
                        run = repository.cancel_claimed_run(
                            run_id,
                            self.worker_id,
                            execution_metadata={
                                **metadata,
                                "cancellation_reason": "requested",
                            },
                            duration_seconds=perf_counter() - started,
                        )
                        session.commit()
                        return run.status
                    return "lease_lost"
                else:
                    self._set_monitor_status(
                        "busy",
                        current_run_id=run_id,
                        last_error=(
                            f"{type(exc).__name__}: Experiment execution failed."
                        ),
                    )
                    return run.status
