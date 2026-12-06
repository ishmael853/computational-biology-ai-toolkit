
# Docker Execution Sandbox

## Overview

The Computational Biology & AI Evaluation Toolkit uses Docker to execute and evaluate AI-generated Python code in a restricted Linux container.

The sandbox prevents generated code from running directly on the Windows host. It combines container isolation, resource limits, execution timeouts, bounded output collection, and scientific validation.

## Architecture

The execution pipeline is:

1. An AI provider generates Python code.
2. The generated source is checked for basic structural and syntax requirements.
3. The execution manager starts a restricted Docker container.
4. The scientific validator runs candidate code inside the container.
5. Candidate results are compared against trusted benchmark cases.
6. An execution report records the outcome, errors, and resource configuration.

The toolkit currently supports integration with a local Ollama model.

## Docker Image

| Property | Configuration |
|---|---|
| Image | `bio-ai-sandbox:1.0` |
| Base image | `python:3.14-slim` |
| Python | 3.14 |
| Execution user | UID/GID 10001 |
| Working directory | `/sandbox` |

## Security Controls

The execution manager applies the following Docker restrictions:

| Control | Configuration |
|---|---|
| User privileges | Non-root user (10001:10001) |
| Network | Disabled (`--network none`) |
| Memory | Configurable; default 128 MB |
| CPU | Configurable; default 0.5 cores |
| Processes | Configurable; default maximum 32 |
| Root filesystem | Read-only |
| Temporary storage | Restricted `/tmp` tmpfs |
| Linux capabilities | All dropped |
| Privilege escalation | Disabled |
| Host directory mounts | None |
| Docker socket | Not mounted |
| Python execution | Isolated mode (`python -I`) |

Resource limits are validated before execution. Configurable limits include memory, CPU, process count, temporary storage, timeout, and maximum output size.

## Execution Manager

The secure execution manager is implemented in:

`src/bio_toolkit/sandbox_executor.py`

Its responsibilities include:

- Starting Docker containers through subprocess execution.
- Using `shell=False` when invoking Docker.
- Disabling container networking.
- Applying resource and filesystem restrictions.
- Enforcing execution timeouts.
- Collecting bounded standard output and standard error.
- Terminating timed-out processes and cleaning up containers.
- Returning structured execution results.

The configured output limit applies independently to standard output and standard error.

## Scientific Validation

Scientific candidate evaluation is implemented in:

`src/bio_toolkit/scientific_validator.py`

The validator:

- Loads trusted scientific benchmark cases.
- Executes candidate Python code inside Docker.
- Evaluates the required `calculate_gc_content(sequence)` function.
- Checks returned values against reference results.
- Handles expected exceptions and invalid inputs.
- Applies configurable numerical tolerances.
- Rejects timeouts, malformed execution results, and failed worker processes.

The current benchmark includes 15 DNA sequence cases and supports IUPAC ambiguity symbols.

The validator's supervisor launches a separate Python worker process inside the same Docker container. This provides process separation, but it is not an independent container or additional security boundary.

## Ollama Integration

The Ollama-to-sandbox workflow is implemented in:

`src/bio_toolkit/ollama_sandbox_integration.py`

The integration:

1. Requests a scientific Python solution from Ollama.
2. Parses and checks the generated response.
3. Validates the required function structure.
4. Executes scientific validation inside Docker.
5. Produces a structured execution report.

The workflow uses the existing benchmark dataset and trusted validation logic.

## Execution Reporting

Structured execution reporting is implemented in:

`src/bio_toolkit/execution_reporting.py`

Reports include:

- Execution success or failure.
- Candidate identification.
- Scientific validation results.
- Error descriptions and classifications.
- Error severity.
- Applied resource limits.
- Machine-readable JSON output.

Error categories include syntax errors, runtime errors, timeouts, memory limits, process limits, output limits, sandbox failures, and scientific validation failures.

## Build the Docker Image

Run from the project root:

```powershell
docker build -t bio-ai-sandbox:1.0 ./sandbox
```

## Basic Execution Test

```powershell
docker run --rm bio-ai-sandbox:1.0
```

## Restricted Execution Test

```powershell
docker run --rm --network none --memory 128m --cpus 0.5 --pids-limit 32 --read-only --tmpfs /tmp:rw,noexec,nosuid,nodev,size=16m --cap-drop ALL --security-opt no-new-privileges --user 10001:10001 bio-ai-sandbox:1.0 python -I -c "print('Sandbox execution successful')"
```

## Running Tests

Run the standard test suite:

```powershell
pytest -q
```

Run sandbox executor tests:

```powershell
pytest tests/test_sandbox_executor.py -q
```

Run scientific validator tests:

```powershell
pytest tests/test_scientific_validator.py -q
```

An optional real-Docker timeout integration test is available. Enable it in PowerShell:

```powershell
$env:RUN_DOCKER_SECURITY_TESTS = "1"
pytest tests/test_scientific_validator.py -q -k infinite_loop
Remove-Item Env:RUN_DOCKER_SECURITY_TESTS
```

This integration test verifies that an infinite-loop candidate is stopped by the configured execution timeout.

## Security Limitations

Docker isolation reduces risk but does not provide an absolute security guarantee.

Important limitations:

- Generated code can access files and resources available inside its container.
- The scientific worker process shares the container's user, filesystem, network namespace, and resource limits.
- A read-only root filesystem prevents ordinary writes to that filesystem, but the configured temporary filesystem remains writable.
- Container isolation still depends on the security of the host operating system, Docker daemon, Linux kernel, and container runtime.
- Resource limits reduce resource exhaustion risks but do not eliminate every possible denial-of-service or container escape vulnerability.

Operational requirements:

- Never execute generated code directly on the Windows host.
- Never mount sensitive host directories into the execution container.
- Never expose the Docker socket to generated code.
- Keep container networking disabled.
- Review and update the base image regularly.
- Do not treat Docker isolation as a substitute for security review.

## Development Status

| Stage | Description | Status |
|---|---|---|
| 4.1 | Docker sandbox environment | Complete |
| 4.2 | Secure Python execution manager | Complete |
| 4.3 | Timeout and resource-limit enforcement | Complete |
| 4.4 | Scientific test execution and validation | Complete |
| 4.5 | Execution reports and error classification | Complete |
| 4.6 | Ollama-to-sandbox integration | Complete |
| 4.7 | Security tests, documentation, and final integration | In progress |
