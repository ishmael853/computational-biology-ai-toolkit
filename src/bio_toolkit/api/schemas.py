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
