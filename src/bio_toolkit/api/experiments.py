from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from bio_toolkit.api.dependencies import get_current_user, get_db_session
from bio_toolkit.api.schemas import (
    ExperimentCreateRequest,
    ExperimentResponse,
    ExperimentRunCreateRequest,
    ExperimentRunResponse,
    ExperimentUpdateRequest,
)
from bio_toolkit.experiment_comparison import compare_persisted_experiment_runs
from bio_toolkit.experiment_comparison_reporting import (
    create_experiment_comparison_report,
)
from bio_toolkit.persistence.models import User
from bio_toolkit.persistence.repository import ExperimentRepository

router = APIRouter(prefix="/api/v1/experiments", tags=["experiments"])


@router.post("", response_model=ExperimentResponse, status_code=status.HTTP_201_CREATED)
def create_experiment(
    request: ExperimentCreateRequest,
    session: Session = Depends(get_db_session),
    user: User = Depends(get_current_user),
) -> ExperimentResponse:
    if user.role not in {"admin", "researcher"}:
        raise HTTPException(status_code=403, detail="Insufficient permissions.")

    repository = ExperimentRepository(session)
    experiment = repository.create_experiment(
        name=request.name,
        description=request.description,
        configuration=request.configuration,
        owner_id=user.id,
    )
    session.commit()
    session.refresh(experiment)
    return ExperimentResponse.model_validate(experiment)


@router.get("", response_model=list[ExperimentResponse])
def list_experiments(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_db_session),
    user: User = Depends(get_current_user),
) -> list[ExperimentResponse]:
    repository = ExperimentRepository(session)
    experiments = (
        repository.list_all_experiments(limit, offset)
        if user.role == "admin"
        else repository.list_experiments_for_owner(user.id, limit, offset)
    )
    return [ExperimentResponse.model_validate(item) for item in experiments]


@router.get("/{experiment_id}", response_model=ExperimentResponse)
def get_experiment(
    experiment_id: UUID,
    session: Session = Depends(get_db_session),
    user: User = Depends(get_current_user),
) -> ExperimentResponse:
    experiment = ExperimentRepository(session).get_accessible_experiment(
        experiment_id,
        user.id,
        is_admin=user.role == "admin",
    )
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")

    return ExperimentResponse.model_validate(experiment)


@router.patch("/{experiment_id}", response_model=ExperimentResponse)
def update_experiment(
    experiment_id: UUID,
    request: ExperimentUpdateRequest,
    session: Session = Depends(get_db_session),
    user: User = Depends(get_current_user),
) -> ExperimentResponse:
    if user.role not in {"admin", "researcher"}:
        raise HTTPException(status_code=403, detail="Insufficient permissions.")

    repository = ExperimentRepository(session)
    experiment = repository.get_accessible_experiment(
        experiment_id,
        user.id,
        is_admin=user.role == "admin",
    )
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")

    changes = request.model_dump(exclude_unset=True)
    if not changes:
        raise HTTPException(status_code=422, detail="No update fields provided.")

    if ("name" in changes and changes["name"] is None) or (
        "configuration" in changes and changes["configuration"] is None
    ):
        raise HTTPException(
            status_code=422, detail="Name and configuration cannot be null."
        )

    for field, value in changes.items():
        setattr(experiment, field, value)

    session.commit()
    session.refresh(experiment)
    return ExperimentResponse.model_validate(experiment)


@router.post(
    "/{experiment_id}/runs",
    response_model=ExperimentRunResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_experiment_run(
    experiment_id: UUID,
    request: ExperimentRunCreateRequest,
    session: Session = Depends(get_db_session),
    user: User = Depends(get_current_user),
) -> ExperimentRunResponse:
    if user.role not in {"admin", "researcher"}:
        raise HTTPException(status_code=403, detail="Insufficient permissions.")

    repository = ExperimentRepository(session)
    experiment = repository.get_accessible_experiment(
        experiment_id,
        user.id,
        is_admin=user.role == "admin",
    )
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")

    run = repository.create_run(
        experiment_id=experiment.id,
        provider=request.provider,
        model_name=request.model_name,
        configuration_snapshot=request.configuration_snapshot,
        model_version=request.model_version,
        dataset_name=request.dataset_name,
        dataset_version=request.dataset_version,
        prompt_version=request.prompt_version,
        report_schema_version=request.report_schema_version,
        max_attempts=request.max_attempts,
    )
    session.commit()
    session.refresh(run)
    return ExperimentRunResponse.model_validate(run)


@router.get(
    "/{experiment_id}/runs",
    response_model=list[ExperimentRunResponse],
)
def list_experiment_runs(
    experiment_id: UUID,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_db_session),
    user: User = Depends(get_current_user),
) -> list[ExperimentRunResponse]:
    repository = ExperimentRepository(session)
    experiment = repository.get_accessible_experiment(
        experiment_id,
        user.id,
        is_admin=user.role == "admin",
    )
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")

    runs = repository.list_runs(experiment.id, limit=limit, offset=offset)
    return [ExperimentRunResponse.model_validate(run) for run in runs]


@router.get("/{experiment_id}/comparison")
def compare_experiment_runs(
    experiment_id: UUID,
    session: Session = Depends(get_db_session),
    user: User = Depends(get_current_user),
) -> dict[str, object]:
    repository = ExperimentRepository(session)
    experiment = repository.get_accessible_experiment(
        experiment_id,
        user.id,
        is_admin=user.role == "admin",
    )
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")

    try:
        return compare_persisted_experiment_runs(session, experiment.id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/{experiment_id}/comparison/report")
def export_experiment_comparison_report(
    experiment_id: UUID,
    session: Session = Depends(get_db_session),
    user: User = Depends(get_current_user),
) -> dict[str, object]:
    repository = ExperimentRepository(session)
    experiment = repository.get_accessible_experiment(
        experiment_id,
        user.id,
        is_admin=user.role == "admin",
    )
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")

    try:
        comparison = compare_persisted_experiment_runs(session, experiment.id)
        return create_experiment_comparison_report(comparison)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/{experiment_id}/runs/{run_id}/cancel",
    response_model=ExperimentRunResponse,
)
def cancel_experiment_run(
    experiment_id: UUID,
    run_id: UUID,
    session: Session = Depends(get_db_session),
    user: User = Depends(get_current_user),
) -> ExperimentRunResponse:
    if user.role not in {"admin", "researcher"}:
        raise HTTPException(status_code=403, detail="Insufficient permissions.")

    repository = ExperimentRepository(session)
    experiment = repository.get_accessible_experiment(
        experiment_id,
        user.id,
        is_admin=user.role == "admin",
    )
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")

    run = repository.get_run(run_id)
    if run is None or run.experiment_id != experiment.id:
        raise HTTPException(status_code=404, detail="Run not found.")

    cancelled_run = repository.request_run_cancellation(run.id)
    if cancelled_run is None:
        raise HTTPException(status_code=404, detail="Run not found.")

    session.commit()
    session.refresh(cancelled_run)
    return ExperimentRunResponse.model_validate(cancelled_run)
