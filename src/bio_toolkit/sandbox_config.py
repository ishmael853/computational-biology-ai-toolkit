"""Validated resource configuration for Docker sandbox execution."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SandboxResourceLimits:
    """Immutable resource limits applied to a sandbox container."""

    memory_megabytes: int = 128
    cpu_cores: float = 0.5
    max_processes: int = 32
    temporary_storage_megabytes: int = 16
    max_timeout_seconds: float = 60.0
    max_output_bytes: int = 64 * 1024

    def __post_init__(self) -> None:
        """Reject unsafe or invalid resource configurations."""
        if isinstance(self.memory_megabytes, bool) or not isinstance(
            self.memory_megabytes, int
        ):
            raise TypeError("memory_megabytes must be an integer")

        if not 16 <= self.memory_megabytes <= 1024:
            raise ValueError("memory_megabytes must be between 16 and 1024")

        if isinstance(self.cpu_cores, bool) or not isinstance(
            self.cpu_cores, (int, float)
        ):
            raise TypeError("cpu_cores must be a number")

        if not math.isfinite(self.cpu_cores) or not 0.1 <= self.cpu_cores <= 2.0:
            raise ValueError("cpu_cores must be between 0.1 and 2.0")

        if isinstance(self.max_processes, bool) or not isinstance(
            self.max_processes, int
        ):
            raise TypeError("max_processes must be an integer")

        if not 1 <= self.max_processes <= 256:
            raise ValueError("max_processes must be between 1 and 256")

        if isinstance(self.temporary_storage_megabytes, bool) or not isinstance(
            self.temporary_storage_megabytes, int
        ):
            raise TypeError("temporary_storage_megabytes must be an integer")

        if not 1 <= self.temporary_storage_megabytes <= 128:
            raise ValueError("temporary_storage_megabytes must be between 1 and 128")

        if isinstance(self.max_timeout_seconds, bool) or not isinstance(
            self.max_timeout_seconds, (int, float)
        ):
            raise TypeError("max_timeout_seconds must be a number")

        if (
            not math.isfinite(self.max_timeout_seconds)
            or not 1 <= self.max_timeout_seconds <= 60
        ):
            raise ValueError("max_timeout_seconds must be between 1 and 60")

        if isinstance(self.max_output_bytes, bool) or not isinstance(
            self.max_output_bytes, int
        ):
            raise TypeError("max_output_bytes must be an integer")

        if not 1024 <= self.max_output_bytes <= 1024 * 1024:
            raise ValueError("max_output_bytes must be between 1024 and 1048576")


DEFAULT_RESOURCE_LIMITS = SandboxResourceLimits()
