"""Secure execution of Python code inside an isolated Docker container."""

from __future__ import annotations

import math
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass

from bio_toolkit.sandbox_config import (
    DEFAULT_RESOURCE_LIMITS,
    SandboxResourceLimits,
)

DEFAULT_SANDBOX_IMAGE = "bio-ai-sandbox:1.0"
DEFAULT_TIMEOUT_SECONDS = 10.0
MAX_TIMEOUT_SECONDS = DEFAULT_RESOURCE_LIMITS.max_timeout_seconds
MAX_OUTPUT_BYTES = DEFAULT_RESOURCE_LIMITS.max_output_bytes


class SandboxExecutionError(RuntimeError):
    """Raised when the Docker sandbox cannot execute a request."""


class _DefaultTimeout:
    """Sentinel indicating that the caller omitted the timeout."""


_DEFAULT_TIMEOUT = _DefaultTimeout()


@dataclass(frozen=True)
class DockerExecutionResult:
    """Structured result returned by a sandbox execution."""

    stdout: str
    stderr: str
    returncode: int
    timed_out: bool
    duration_seconds: float
    output_truncated: bool = False


class _BoundedOutputCollector:
    """Collect subprocess output without retaining more than the configured limit."""

    def __init__(self, stream, limit: int = MAX_OUTPUT_BYTES) -> None:
        self.stream = stream
        self.limit = limit
        self.data = bytearray()
        self.truncated = False
        self._lock = threading.Lock()

    def collect(self) -> None:
        while True:
            chunk = self.stream.read1(8192)

            if not chunk:
                break

            with self._lock:
                remaining = self.limit - len(self.data)

                if remaining > 0:
                    self.data.extend(chunk[:remaining])

                if len(chunk) > remaining:
                    self.truncated = True

    def get_text(self) -> str:
        with self._lock:
            return self.data.decode("utf-8", errors="replace")

    def was_truncated(self) -> bool:
        with self._lock:
            return self.truncated


def _terminate_process(process: subprocess.Popen) -> None:
    """Kill and reap a subprocess within a bounded period."""
    try:
        process.kill()
    except OSError:
        # The process may already have exited; still attempt to reap it.
        pass

    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired as exc:
        raise SandboxExecutionError(
            "Docker process did not terminate after being killed."
        ) from exc
    except OSError as exc:
        raise SandboxExecutionError(f"Unable to reap Docker process: {exc}") from exc


def _cleanup_container(container_name: str) -> None:
    """Force-remove a named execution container."""
    try:
        subprocess.run(
            ["docker", "rm", "--force", container_name],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            shell=False,
        )
    except OSError, subprocess.SubprocessError:
        pass


def _build_docker_command(
    container_name: str,
    resource_limits: SandboxResourceLimits,
) -> list[str]:
    """Build a Docker command using validated resource limits."""
    temporary_storage = (
        f"/tmp:rw,noexec,nosuid,nodev,"
        f"size={resource_limits.temporary_storage_megabytes}m"
    )

    return [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--interactive",
        "--pull=never",
        "--network",
        "none",
        "--memory",
        f"{resource_limits.memory_megabytes}m",
        "--cpus",
        f"{resource_limits.cpu_cores:g}",
        "--pids-limit",
        str(resource_limits.max_processes),
        "--read-only",
        "--tmpfs",
        temporary_storage,
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        "10001:10001",
        DEFAULT_SANDBOX_IMAGE,
        "python",
        "-I",
        "-",
    ]


def execute_python_code(
    source_code: str,
    timeout_seconds: float | _DefaultTimeout = _DEFAULT_TIMEOUT,
    resource_limits: SandboxResourceLimits = DEFAULT_RESOURCE_LIMITS,
) -> DockerExecutionResult:
    """Execute Python source code inside a restricted Docker container.

    Source code is supplied through standard input. No host files or
    Docker socket are mounted into the container.
    """
    if not isinstance(source_code, str):
        raise TypeError("source_code must be a string")

    if not source_code.strip():
        raise ValueError("source_code cannot be empty")

    if not isinstance(resource_limits, SandboxResourceLimits):
        raise TypeError("resource_limits must be SandboxResourceLimits")

    if isinstance(timeout_seconds, _DefaultTimeout):
        timeout_seconds = min(
            DEFAULT_TIMEOUT_SECONDS,
            resource_limits.max_timeout_seconds,
        )

    if isinstance(timeout_seconds, bool) or not isinstance(
        timeout_seconds, (int, float)
    ):
        raise TypeError("timeout_seconds must be a number")

    if not math.isfinite(timeout_seconds):
        raise ValueError("timeout_seconds must be finite")

    if timeout_seconds <= 0 or timeout_seconds > resource_limits.max_timeout_seconds:
        raise ValueError(
            "timeout_seconds must be greater than 0 and no greater than "
            f"{resource_limits.max_timeout_seconds}"
        )

    container_name = f"bio-ai-exec-{uuid.uuid4().hex}"

    command = _build_docker_command(container_name, resource_limits)

    started_at = time.monotonic()

    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
        )
    except FileNotFoundError as exc:
        raise SandboxExecutionError(
            "Docker executable was not found. Install Docker and ensure it "
            "is available on PATH."
        ) from exc
    except OSError as exc:
        raise SandboxExecutionError(f"Unable to start Docker execution: {exc}") from exc

    assert process.stdin is not None
    assert process.stdout is not None
    assert process.stderr is not None

    stdout_collector = _BoundedOutputCollector(
        process.stdout,
        resource_limits.max_output_bytes,
    )
    stderr_collector = _BoundedOutputCollector(
        process.stderr,
        resource_limits.max_output_bytes,
    )

    stdout_thread = threading.Thread(
        target=stdout_collector.collect,
        daemon=True,
    )
    stderr_thread = threading.Thread(
        target=stderr_collector.collect,
        daemon=True,
    )

    stdout_thread.start()
    stderr_thread.start()

    try:
        process.stdin.write(source_code.encode("utf-8"))
        process.stdin.close()
    except BrokenPipeError, OSError:
        try:
            process.stdin.close()
        except OSError:
            pass

    termination_error: SandboxExecutionError | None = None

    try:
        process.wait(timeout=timeout_seconds)
        timed_out = False
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            _terminate_process(process)
        except SandboxExecutionError as exc:
            termination_error = exc
        finally:
            _cleanup_container(container_name)

    stdout_thread.join(timeout=5)
    stderr_thread.join(timeout=5)

    if termination_error is not None:
        raise termination_error

    if stdout_thread.is_alive() or stderr_thread.is_alive():
        raise SandboxExecutionError(
            "Output collection did not finish within the allowed time."
        )

    duration = time.monotonic() - started_at

    output_truncated = (
        stdout_collector.was_truncated() or stderr_collector.was_truncated()
    )

    return DockerExecutionResult(
        stdout=stdout_collector.get_text(),
        stderr=stderr_collector.get_text(),
        returncode=process.returncode if not timed_out else -1,
        timed_out=timed_out,
        duration_seconds=duration,
        output_truncated=output_truncated,
    )
