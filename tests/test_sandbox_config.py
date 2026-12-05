"""Tests for sandbox resource configuration."""

import math

import pytest

from src.bio_toolkit.sandbox_config import (
    DEFAULT_RESOURCE_LIMITS,
    SandboxResourceLimits,
)


def test_default_resource_limits() -> None:
    limits = DEFAULT_RESOURCE_LIMITS

    assert limits.memory_megabytes == 128
    assert limits.cpu_cores == 0.5
    assert limits.max_processes == 32
    assert limits.temporary_storage_megabytes == 16
    assert limits.max_timeout_seconds == 60.0
    assert limits.max_output_bytes == 65536


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("memory_megabytes", 16),
        ("memory_megabytes", 1024),
        ("cpu_cores", 0.1),
        ("cpu_cores", 2.0),
        ("max_processes", 1),
        ("max_processes", 256),
        ("temporary_storage_megabytes", 1),
        ("temporary_storage_megabytes", 128),
        ("max_timeout_seconds", 1),
        ("max_timeout_seconds", 60),
        ("max_output_bytes", 1024),
        ("max_output_bytes", 1048576),
    ],
)
def test_valid_boundary_values(field: str, value: int | float) -> None:
    limits = SandboxResourceLimits(**{field: value})
    assert getattr(limits, field) == value


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("memory_megabytes", 0),
        ("memory_megabytes", 1025),
        ("cpu_cores", 0),
        ("cpu_cores", 2.1),
        ("cpu_cores", math.inf),
        ("cpu_cores", math.nan),
        ("max_processes", 0),
        ("max_processes", 257),
        ("temporary_storage_megabytes", 0),
        ("temporary_storage_megabytes", 129),
        ("max_timeout_seconds", 0),
        ("max_timeout_seconds", 61),
        ("max_timeout_seconds", math.inf),
        ("max_output_bytes", 0),
        ("max_output_bytes", 1048577),
    ],
)
def test_invalid_values_are_rejected(field: str, value: int | float) -> None:
    with pytest.raises(ValueError):
        SandboxResourceLimits(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("memory_megabytes", True),
        ("memory_megabytes", 128.5),
        ("cpu_cores", True),
        ("max_processes", True),
        ("max_processes", 2.5),
        ("temporary_storage_megabytes", True),
        ("max_timeout_seconds", True),
        ("max_output_bytes", True),
        ("max_output_bytes", 2048.5),
    ],
)
def test_wrong_types_are_rejected(field: str, value: object) -> None:
    with pytest.raises(TypeError):
        SandboxResourceLimits(**{field: value})


def test_resource_limits_are_immutable() -> None:
    with pytest.raises(AttributeError):
        DEFAULT_RESOURCE_LIMITS.memory_megabytes = 256  # type: ignore[misc]
