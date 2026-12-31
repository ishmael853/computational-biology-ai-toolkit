from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field, SecretStr


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    password: SecretStr = Field(min_length=12, max_length=256)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class CurrentUserResponse(BaseModel):
    id: str
    email: EmailStr
    role: str
    is_active: bool


class ExperimentCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=5000)
    configuration: dict[str, object] = Field(default_factory=dict)


class ExperimentUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=5000)
    configuration: dict[str, object] | None = None


class ExperimentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    description: str | None
    owner_id: UUID | None
    configuration: dict[str, object]
    created_at: datetime
    updated_at: datetime


class ExperimentRunCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1, max_length=100)
    model_name: str = Field(min_length=1, max_length=200)
    model_version: str | None = Field(default=None, max_length=100)
    dataset_name: str | None = Field(default=None, max_length=200)
    dataset_version: str | None = Field(default=None, max_length=100)
    prompt_version: str | None = Field(default=None, max_length=100)
    report_schema_version: str | None = Field(default=None, max_length=50)
    configuration_snapshot: dict[str, object] = Field(default_factory=dict)
    max_attempts: int = Field(default=3, ge=1, le=10)


class ExperimentRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    experiment_id: UUID
    status: str
    provider: str
    model_name: str
    model_version: str | None
    dataset_name: str | None
    dataset_version: str | None
    prompt_version: str | None
    report_schema_version: str | None
    attempt_count: int
    max_attempts: int
    available_at: datetime
    started_at: datetime | None
    cancel_requested_at: datetime | None
    completed_at: datetime | None
    duration_seconds: float | None
    configuration_snapshot: dict[str, object]
    execution_metadata: dict[str, object]
    report: dict[str, object] | None
    created_at: datetime


class WorkerInstanceResponse(BaseModel):
    instance_id: str
    worker_id: str
    status: str
    is_stale: bool
    started_at: datetime
    last_heartbeat_at: datetime
    current_run_id: UUID | None
    last_completed_at: datetime | None
    last_error: str | None


class WorkerQueueMetricsResponse(BaseModel):
    pending: int
    running: int
    completed: int
    failed: int
    cancelled: int
    total: int


class PrimerDesignRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    template: str = Field(min_length=1, max_length=10000)
    min_length: int = Field(default=18, ge=1, le=100)
    max_length: int = Field(default=25, ge=1, le=100)
    min_gc: float = Field(default=40.0, ge=0, le=100)
    max_gc: float = Field(default=60.0, ge=0, le=100)
    min_tm: float = Field(default=50.0, ge=0)
    max_tm: float = Field(default=65.0, ge=0)
    min_amplicon_size: int = Field(default=100, ge=1, le=10000)
    max_amplicon_size: int = Field(default=1000, ge=1, le=10000)
    max_results: int = Field(default=10, ge=1, le=100)
