from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from bio_toolkit.api.dependencies import get_db_session, require_roles
from bio_toolkit.api.schemas import (
    WorkerInstanceResponse,
    WorkerQueueMetricsResponse,
)
from bio_toolkit.persistence.models import User
from bio_toolkit.persistence.repository import ExperimentRepository

router = APIRouter(prefix="/api/v1/admin", tags=["admin"])


@router.get("/workers", response_model=list[WorkerInstanceResponse])
def list_worker_instances(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    stale_after_seconds: int = Query(default=30, ge=1, le=3600),
    _admin: User = Depends(require_roles("admin")),
    session: Session = Depends(get_db_session),
) -> list[WorkerInstanceResponse]:
    """List workers and calculate staleness from heartbeat age."""
    stale_before = datetime.now(UTC) - timedelta(seconds=stale_after_seconds)
    workers = ExperimentRepository(session).list_workers(limit=limit, offset=offset)

    responses = []
    for worker in workers:
        heartbeat = worker.last_heartbeat_at
        if heartbeat.tzinfo is None:
            heartbeat = heartbeat.replace(tzinfo=UTC)
        else:
            heartbeat = heartbeat.astimezone(UTC)

        responses.append(
            WorkerInstanceResponse(
                instance_id=worker.instance_id,
                worker_id=worker.worker_id,
                status=worker.status,
                is_stale=worker.status != "stopped" and heartbeat < stale_before,
                started_at=worker.started_at,
                last_heartbeat_at=worker.last_heartbeat_at,
                current_run_id=worker.current_run_id,
                last_completed_at=worker.last_completed_at,
                last_error=worker.last_error,
            )
        )
    return responses


@router.get("/workers/queue", response_model=WorkerQueueMetricsResponse)
def get_worker_queue_metrics(
    _admin: User = Depends(require_roles("admin")),
    session: Session = Depends(get_db_session),
) -> WorkerQueueMetricsResponse:
    """Return aggregate run counts by queue lifecycle status."""
    counts = ExperimentRepository(session).get_run_status_counts()
    return WorkerQueueMetricsResponse(**counts)
