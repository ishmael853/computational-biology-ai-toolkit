import logging
from datetime import UTC, datetime
from threading import Event, Thread
from uuid import uuid4

from sqlalchemy.orm import sessionmaker

from bio_toolkit.persistence.repository import _UNSET, ExperimentRepository

logger = logging.getLogger(__name__)


class WorkerMonitor:
    """Track one worker process independently of its experiment-run leases."""

    def __init__(
        self,
        session_factory: sessionmaker,
        worker_id: str,
        heartbeat_interval_seconds: float = 10.0,
        instance_id: str | None = None,
    ) -> None:
        if not isinstance(heartbeat_interval_seconds, (int, float)) or (
            isinstance(heartbeat_interval_seconds, bool)
            or heartbeat_interval_seconds <= 0
        ):
            raise ValueError("heartbeat_interval_seconds must be positive.")

        self.session_factory = session_factory
        self.worker_id = worker_id
        self.instance_id = instance_id or uuid4().hex
        self.heartbeat_interval_seconds = float(heartbeat_interval_seconds)
        self._stop_event = Event()
        self._thread = Thread(
            target=self._heartbeat_loop,
            name=f"worker-heartbeat-{self.instance_id}",
            daemon=True,
        )
        self._started = False
        self._ever_started = False

    def _update_status(
        self,
        status: str,
        current_run_id=None,
        last_completed_at: datetime | None = None,
        last_error: str | None | object = _UNSET,
    ) -> None:
        with self.session_factory() as session:
            repository = ExperimentRepository(session)
            updated = repository.update_worker_status(
                self.instance_id,
                status,
                current_run_id=current_run_id,
                last_completed_at=last_completed_at,
                last_error=last_error,
            )
            if not updated:
                raise RuntimeError(
                    f"Worker instance {self.instance_id!r} is not registered."
                )
            session.commit()

    def start(self) -> None:
        if self._started:
            raise RuntimeError("Worker monitor has already been started.")
        if self._ever_started:
            raise RuntimeError("Worker monitor instances can only be started once.")

        with self.session_factory() as session:
            ExperimentRepository(session).register_worker(
                self.instance_id,
                self.worker_id,
                now=datetime.now(UTC),
            )
            session.commit()

        self._ever_started = True
        self._thread.start()
        self._started = True
        try:
            self._update_status("idle")
        except Exception:
            self._stop_event.set()
            self._thread.join()
            self._started = False
            raise

    def set_status(
        self,
        status: str,
        current_run_id=None,
        last_completed_at: datetime | None = None,
        last_error: str | None | object = _UNSET,
    ) -> None:
        if not self._started:
            raise RuntimeError("Worker monitor has not been started.")
        self._update_status(
            status,
            current_run_id=current_run_id,
            last_completed_at=last_completed_at,
            last_error=last_error,
        )

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(self.heartbeat_interval_seconds):
            try:
                with self.session_factory() as session:
                    repository = ExperimentRepository(session)
                    if not repository.heartbeat_worker(self.instance_id):
                        logger.error(
                            "Worker heartbeat failed: instance %s is not registered.",
                            self.instance_id,
                        )
                        continue
                    session.commit()
            except Exception:
                logger.exception(
                    "Worker heartbeat failed for instance %s.",
                    self.instance_id,
                )

    def stop(self) -> None:
        if not self._started:
            return

        status_error = None
        try:
            self._update_status("stopping")
        except Exception as exc:
            status_error = exc
        finally:
            self._stop_event.set()
            self._thread.join()

        try:
            self._update_status("stopped")
        except Exception:
            if status_error is None:
                raise
            logger.exception("Worker monitor could not record its stopped status.")
        finally:
            self._started = False

        if status_error is not None:
            raise status_error
