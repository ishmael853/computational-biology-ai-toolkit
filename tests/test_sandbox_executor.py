import io
import subprocess
from unittest.mock import patch

import pytest

from bio_toolkit.sandbox_config import SandboxResourceLimits
from bio_toolkit.sandbox_executor import (
    DEFAULT_SANDBOX_IMAGE,
    MAX_OUTPUT_BYTES,
    DockerExecutionResult,
    SandboxExecutionError,
    _BoundedOutputCollector,
    _build_docker_command,
    _cleanup_container,
    _terminate_process,
    execute_python_code,
)


class RecordingStdin(io.BytesIO):
    """Record written input even after the stream is closed."""

    def __init__(self):
        super().__init__()
        self.closed_value = b""

    def close(self):
        self.closed_value = super().getvalue()
        super().close()

    def getvalue(self):
        if self.closed:
            return self.closed_value
        return super().getvalue()


class FakeProcess:
    """Simulate a Docker subprocess."""

    def __init__(
        self,
        stdout: bytes = b"",
        stderr: bytes = b"",
        returncode: int = 0,
        timeout: bool = False,
    ):
        self.stdin = RecordingStdin()
        self.stdout = io.BytesIO(stdout)
        self.stderr = io.BytesIO(stderr)
        self.returncode = returncode
        self.timeout = timeout
        self.wait_calls = 0
        self.killed = False

    def wait(self, timeout=None):
        self.wait_calls += 1

        if self.timeout and self.wait_calls == 1:
            raise subprocess.TimeoutExpired("docker", timeout)

        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9


def mock_process(process):
    return patch(
        "bio_toolkit.sandbox_executor.subprocess.Popen",
        return_value=process,
    )


def test_successful_execution():
    process = FakeProcess(stdout=b"Hello sandbox\n")

    with mock_process(process) as mock_popen:
        result = execute_python_code("print('Hello sandbox')")

    assert result.stdout == "Hello sandbox\n"
    assert result.stderr == ""
    assert result.returncode == 0
    assert result.timed_out is False
    assert result.output_truncated is False
    assert result.duration_seconds >= 0
    mock_popen.assert_called_once()


def test_execution_returns_structured_result():
    process = FakeProcess(stdout=b"42\n")

    with mock_process(process):
        result = execute_python_code("print(42)")

    assert isinstance(result, DockerExecutionResult)


def test_execution_captures_stderr():
    process = FakeProcess(
        stderr=b"NameError: undefined variable\n",
        returncode=1,
    )

    with mock_process(process):
        result = execute_python_code("print(undefined_variable)")

    assert "NameError" in result.stderr
    assert result.returncode == 1


def test_execution_handles_nonzero_exit_code():
    process = FakeProcess(returncode=2)

    with mock_process(process):
        result = execute_python_code("raise SystemExit(2)")

    assert result.returncode == 2
    assert result.timed_out is False


def test_execution_passes_source_code_through_stdin():
    process = FakeProcess()

    with mock_process(process):
        execute_python_code("print('test')")

    assert process.stdin.getvalue() == b"print('test')"
    assert process.stdin.closed


def test_timeout_kills_process_and_removes_container():
    process = FakeProcess(timeout=True)

    with (
        mock_process(process),
        patch("bio_toolkit.sandbox_executor._cleanup_container") as mock_cleanup,
    ):
        result = execute_python_code(
            "while True: pass",
            timeout_seconds=1,
        )

    assert result.timed_out is True
    assert result.returncode == -1
    assert process.killed is True
    assert process.wait_calls == 2
    mock_cleanup.assert_called_once()
    assert mock_cleanup.call_args.args[0].startswith("bio-ai-exec-")


def test_timeout_returns_partial_output():
    process = FakeProcess(
        stdout=b"partial output",
        stderr=b"partial error",
        timeout=True,
    )

    with (
        mock_process(process),
        patch("bio_toolkit.sandbox_executor._cleanup_container"),
    ):
        result = execute_python_code(
            "while True: pass",
            timeout_seconds=1,
        )

    assert result.stdout == "partial output"
    assert result.stderr == "partial error"


def test_output_collector_respects_limit():
    collector = _BoundedOutputCollector(
        io.BytesIO(b"abcdefghij"),
        limit=5,
    )

    collector.collect()

    assert collector.get_text() == "abcde"
    assert collector.was_truncated() is True


def test_output_collector_does_not_mark_exact_limit_as_truncated():
    collector = _BoundedOutputCollector(
        io.BytesIO(b"abcde"),
        limit=5,
    )

    collector.collect()

    assert collector.get_text() == "abcde"
    assert collector.was_truncated() is False


def test_output_collector_handles_empty_stream():
    collector = _BoundedOutputCollector(io.BytesIO(b""), limit=5)

    collector.collect()

    assert collector.get_text() == ""
    assert collector.was_truncated() is False


class FailingReadStream:
    def read1(self, size):
        raise OSError("Simulated pipe read failure")


def test_output_collector_records_read_error():
    collector = _BoundedOutputCollector(FailingReadStream(), limit=5)

    collector.collect()

    assert isinstance(collector.error, OSError)
    assert str(collector.error) == "Simulated pipe read failure"


def test_execution_reports_stdout_collection_failure():
    process = FakeProcess()
    process.stdout = FailingReadStream()

    with (
        mock_process(process),
        pytest.raises(
            SandboxExecutionError,
            match="Unable to collect Docker stdout",
        ),
    ):
        execute_python_code("print('test')")


def test_stdout_output_limit_is_enforced():
    process = FakeProcess(stdout=b"A" * (MAX_OUTPUT_BYTES + 100))

    with mock_process(process):
        result = execute_python_code("print('test')")

    assert len(result.stdout.encode("utf-8")) == MAX_OUTPUT_BYTES
    assert result.output_truncated is True


def test_stderr_output_limit_is_enforced():
    process = FakeProcess(stderr=b"E" * (MAX_OUTPUT_BYTES + 100))

    with mock_process(process):
        result = execute_python_code("print('test')")

    assert len(result.stderr.encode("utf-8")) == MAX_OUTPUT_BYTES
    assert result.output_truncated is True


def test_output_truncation_is_detected_across_both_streams():
    process = FakeProcess(
        stdout=b"A" * (MAX_OUTPUT_BYTES + 1),
        stderr=b"B" * (MAX_OUTPUT_BYTES + 1),
    )

    with mock_process(process):
        result = execute_python_code("print('test')")

    assert result.output_truncated is True


@pytest.mark.parametrize("source_code", ["", " ", "\n\t"])
def test_empty_source_code_is_rejected(source_code):
    with pytest.raises(ValueError, match="cannot be empty"):
        execute_python_code(source_code)


def test_non_string_source_code_is_rejected():
    with pytest.raises(TypeError, match="must be a string"):
        execute_python_code(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "timeout",
    [0, -1, 61, float("inf"), float("-inf"), float("nan")],
)
def test_invalid_timeout_is_rejected(timeout):
    with pytest.raises(ValueError):
        execute_python_code("print('test')", timeout_seconds=timeout)


@pytest.mark.parametrize("timeout", ["10", None, True])
def test_non_numeric_timeout_is_rejected(timeout):
    with pytest.raises(TypeError, match="must be a number"):
        execute_python_code(
            "print('test')",
            timeout_seconds=timeout,  # type: ignore[arg-type]
        )


def test_docker_not_found_raises_sandbox_error():
    with patch(
        "bio_toolkit.sandbox_executor.subprocess.Popen",
        side_effect=FileNotFoundError,
    ):
        with pytest.raises(SandboxExecutionError, match="Docker executable"):
            execute_python_code("print('test')")


def test_docker_os_error_raises_sandbox_error():
    with patch(
        "bio_toolkit.sandbox_executor.subprocess.Popen",
        side_effect=OSError("Docker unavailable"),
    ):
        with pytest.raises(SandboxExecutionError, match="Unable to start Docker"):
            execute_python_code("print('test')")


def test_docker_subprocess_error_raises_sandbox_error():
    with patch(
        "bio_toolkit.sandbox_executor.subprocess.Popen",
        side_effect=subprocess.SubprocessError("Docker spawn failed"),
    ):
        with pytest.raises(SandboxExecutionError, match="Unable to start Docker"):
            execute_python_code("print('test')")


def test_docker_command_enforces_security_options():
    process = FakeProcess()

    with mock_process(process) as mock_popen:
        execute_python_code("print('ok')")

    command = mock_popen.call_args.args[0]
    kwargs = mock_popen.call_args.kwargs

    assert command[0] == "docker"
    assert "--network" in command
    assert command[command.index("--network") + 1] == "none"
    assert "--memory" in command
    assert command[command.index("--memory") + 1] == "128m"
    assert "--cpus" in command
    assert command[command.index("--cpus") + 1] == "0.5"
    assert "--pids-limit" in command
    assert command[command.index("--pids-limit") + 1] == "32"
    assert "--read-only" in command
    assert "--cap-drop" in command
    assert command[command.index("--cap-drop") + 1] == "ALL"
    assert "--security-opt" in command
    assert command[command.index("--security-opt") + 1] == "no-new-privileges"
    assert "--user" in command
    assert command[command.index("--user") + 1] == "10001:10001"
    assert DEFAULT_SANDBOX_IMAGE in command
    assert "--pull=never" in command
    assert "--name" in command
    assert command[-3:] == ["python", "-I", "-"]

    assert kwargs["shell"] is False
    assert kwargs["stdin"] == subprocess.PIPE
    assert kwargs["stdout"] == subprocess.PIPE
    assert kwargs["stderr"] == subprocess.PIPE


def test_docker_command_does_not_mount_host_directories():
    process = FakeProcess()

    with mock_process(process) as mock_popen:
        execute_python_code("print('ok')")

    command = mock_popen.call_args.args[0]

    assert not any(argument in command for argument in ["--mount", "-v"])
    assert "--volume" not in command
    assert "--privileged" not in command


def test_docker_command_uses_interactive_stdin_without_tty():
    process = FakeProcess()

    with mock_process(process) as mock_popen:
        execute_python_code("print('ok')")

    command = mock_popen.call_args.args[0]

    assert "--interactive" in command
    assert "--tty" not in command


def test_cleanup_removes_container():
    with patch("bio_toolkit.sandbox_executor.subprocess.run") as mock_run:
        _cleanup_container("bio-ai-exec-test")

    mock_run.assert_called_once_with(
        ["docker", "rm", "--force", "bio-ai-exec-test"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
        shell=False,
    )


def test_cleanup_suppresses_docker_errors():
    with patch(
        "bio_toolkit.sandbox_executor.subprocess.run",
        side_effect=OSError("Docker unavailable"),
    ):
        _cleanup_container("bio-ai-exec-test")


def test_cleanup_suppresses_subprocess_errors():
    with patch(
        "bio_toolkit.sandbox_executor.subprocess.run",
        side_effect=subprocess.TimeoutExpired("docker rm", 10),
    ):
        _cleanup_container("bio-ai-exec-test")


def test_broken_pipe_during_source_submission_terminates_process():
    process = FakeProcess()

    with (
        mock_process(process),
        patch.object(
            process.stdin,
            "write",
            side_effect=BrokenPipeError("Pipe closed"),
        ),
        patch("bio_toolkit.sandbox_executor._cleanup_container") as mock_cleanup,
        pytest.raises(SandboxExecutionError, match="Unable to submit source code"),
    ):
        execute_python_code("print('test')")

    assert process.killed is True
    mock_cleanup.assert_called_once()


def test_broken_pipe_and_stdin_close_error_still_terminate_process():
    process = FakeProcess()

    with (
        mock_process(process),
        patch.object(
            process.stdin,
            "write",
            side_effect=BrokenPipeError("Pipe closed"),
        ),
        patch.object(
            process.stdin,
            "close",
            side_effect=OSError("Pipe already closed"),
        ),
        patch("bio_toolkit.sandbox_executor._cleanup_container") as mock_cleanup,
        pytest.raises(SandboxExecutionError, match="Unable to submit source code"),
    ):
        execute_python_code("print('test')")

    assert process.killed is True
    mock_cleanup.assert_called_once()


def test_partial_source_write_terminates_process():
    process = FakeProcess()

    with (
        mock_process(process),
        patch.object(process.stdin, "write", return_value=1),
        patch("bio_toolkit.sandbox_executor._cleanup_container") as mock_cleanup,
        pytest.raises(SandboxExecutionError, match="incomplete source-code write"),
    ):
        execute_python_code("print('test')")

    assert process.killed is True
    mock_cleanup.assert_called_once()


def test_custom_resource_limits_are_passed_to_docker():
    process = FakeProcess()

    limits = SandboxResourceLimits(
        memory_megabytes=256,
        cpu_cores=1.5,
        max_processes=64,
        temporary_storage_megabytes=32,
    )

    with mock_process(process) as mock_popen:
        execute_python_code(
            "print('custom limits')",
            resource_limits=limits,
        )

    command = mock_popen.call_args.args[0]

    assert command[command.index("--memory") + 1] == "256m"
    assert command[command.index("--cpus") + 1] == "1.5"
    assert command[command.index("--pids-limit") + 1] == "64"
    assert (
        command[command.index("--tmpfs") + 1] == "/tmp:rw,noexec,nosuid,nodev,size=32m"
    )


def test_custom_output_limit_is_enforced():
    limits = SandboxResourceLimits(max_output_bytes=1024)
    process = FakeProcess(stdout=b"A" * 1500)

    with mock_process(process):
        result = execute_python_code(
            "print('test')",
            resource_limits=limits,
        )

    assert len(result.stdout.encode("utf-8")) == 1024
    assert result.output_truncated is True


def test_custom_stderr_output_limit_is_enforced():
    limits = SandboxResourceLimits(max_output_bytes=2048)
    process = FakeProcess(stderr=b"E" * 3000)

    with mock_process(process):
        result = execute_python_code(
            "print('test')",
            resource_limits=limits,
        )

    assert len(result.stderr.encode("utf-8")) == 2048
    assert result.output_truncated is True


def test_timeout_cannot_exceed_custom_maximum():
    limits = SandboxResourceLimits(max_timeout_seconds=5)

    with pytest.raises(ValueError, match="no greater than 5"):
        execute_python_code(
            "print('test')",
            timeout_seconds=6,
            resource_limits=limits,
        )


def test_custom_maximum_timeout_is_accepted():
    limits = SandboxResourceLimits(max_timeout_seconds=5)
    process = FakeProcess()

    with mock_process(process) as mock_popen:
        result = execute_python_code(
            "print('test')",
            timeout_seconds=5,
            resource_limits=limits,
        )

    assert result.timed_out is False
    mock_popen.assert_called_once()


def test_invalid_resource_configuration_type_is_rejected():
    with pytest.raises(TypeError, match="resource_limits"):
        execute_python_code(
            "print('test')",
            resource_limits=None,  # type: ignore[arg-type]
        )


def test_custom_resource_limits_preserve_security_options():
    limits = SandboxResourceLimits(
        memory_megabytes=256,
        cpu_cores=1.0,
        max_processes=64,
        temporary_storage_megabytes=32,
    )
    process = FakeProcess()

    with mock_process(process) as mock_popen:
        execute_python_code(
            "print('secure')",
            resource_limits=limits,
        )

    command = mock_popen.call_args.args[0]

    assert command[command.index("--network") + 1] == "none"
    assert "--read-only" in command
    assert command[command.index("--cap-drop") + 1] == "ALL"
    assert command[command.index("--security-opt") + 1] == "no-new-privileges"
    assert command[command.index("--user") + 1] == "10001:10001"
    assert not any(argument in command for argument in ["--mount", "-v", "--volume"])


def test_terminate_process_kills_and_reaps():
    process = FakeProcess()

    _terminate_process(process)

    assert process.killed is True
    assert process.wait_calls == 1


def test_terminate_process_reaps_after_kill_os_error():
    process = FakeProcess()

    with patch.object(
        process,
        "kill",
        side_effect=OSError("Process already exited"),
    ):
        _terminate_process(process)

    assert process.wait_calls == 1


def test_terminate_process_reports_reaping_timeout():
    process = FakeProcess()

    with (
        patch.object(
            process,
            "wait",
            side_effect=subprocess.TimeoutExpired("docker", 5),
        ),
        patch.object(process, "kill") as mock_kill,
    ):
        with pytest.raises(SandboxExecutionError, match="did not terminate"):
            _terminate_process(process)

    mock_kill.assert_called_once_with()


def test_timeout_attempts_cleanup_when_termination_fails():
    process = FakeProcess(timeout=True)

    with (
        mock_process(process),
        patch(
            "bio_toolkit.sandbox_executor._terminate_process",
            side_effect=SandboxExecutionError("Termination failed"),
        ),
        patch("bio_toolkit.sandbox_executor._cleanup_container") as mock_cleanup,
    ):
        with pytest.raises(SandboxExecutionError, match="Termination failed"):
            execute_python_code("while True: pass", timeout_seconds=1)

    mock_cleanup.assert_called_once()


@pytest.mark.parametrize("failing_start", [1, 2])
def test_reader_thread_start_failure_terminates_process(failing_start):
    process = FakeProcess()
    created_threads = []
    start_count = 0

    class StartFailThread:
        def __init__(self, target, daemon):
            self.target = target
            self.daemon = daemon
            self.started = False
            created_threads.append(self)

        def start(self):
            nonlocal start_count
            start_count += 1
            if start_count == failing_start:
                raise RuntimeError("Simulated thread startup failure")
            self.started = True

        def join(self, timeout=None):
            pass

    with (
        mock_process(process),
        patch(
            "bio_toolkit.sandbox_executor.threading.Thread",
            StartFailThread,
        ),
        patch("bio_toolkit.sandbox_executor._cleanup_container") as mock_cleanup,
        pytest.raises(
            SandboxExecutionError,
            match="Unable to start Docker output collection",
        ),
    ):
        execute_python_code("print('test')")

    assert process.killed is True
    mock_cleanup.assert_called_once()
    assert start_count == failing_start
    assert all(not thread.started for thread in created_threads[failing_start - 1 :])


def test_execution_rejects_incomplete_output_collection():
    process = FakeProcess()

    class StuckThread:
        def __init__(self, target, daemon):
            self.target = target

        def start(self):
            pass

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return True

    with (
        mock_process(process),
        patch("bio_toolkit.sandbox_executor.threading.Thread", StuckThread),
    ):
        with pytest.raises(
            SandboxExecutionError,
            match="Output collection did not finish",
        ):
            execute_python_code("print('test')")


@pytest.mark.parametrize(
    "container_name",
    [
        "",
        "bio-ai-exec-test",
        "bio-ai-exec-" + "A" * 32,
        "bio-ai-exec-" + "g" * 32,
        "--privileged",
        "bio-ai-exec-" + "a" * 31,
        "bio-ai-exec-" + "a" * 33,
        None,
    ],
)
def test_docker_command_rejects_invalid_container_names(container_name):
    with pytest.raises(ValueError, match="generated sandbox identifier"):
        _build_docker_command(container_name, SandboxResourceLimits())


def test_docker_command_accepts_generated_container_name():
    container_name = "bio-ai-exec-" + "a" * 32

    command = _build_docker_command(
        container_name,
        SandboxResourceLimits(),
    )

    assert command[command.index("--name") + 1] == container_name
