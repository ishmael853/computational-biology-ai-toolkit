
# Docker Sandbox Architecture

## 1. Overview

The toolkit uses Docker to execute AI-generated Python code in a constrained environment. This reduces the risk of generated code affecting the host system and provides controlled execution resources.

## 2. Secure Execution Workflow

```mermaid
flowchart TD
    A["AI-Generated Python Code"] --> B["Source Size Validation"]
    B --> C["Python AST Validation"]
    C --> D["Scientific Function Validation"]

    D --> E["Sandbox Execution Manager"]
    E --> F["Docker Container Creation"]

    F --> G["Security Configuration"]

    G --> H["Non-Root User"]
    G --> I["Network Disabled"]
    G --> J["Read-Only Root Filesystem"]
    G --> K["Resource Limits"]
    G --> L["Temporary Storage"]

    H --> M["Python Isolated Execution"]
    I --> M
    J --> M
    K --> M
    L --> M

    M --> N["Candidate Code Execution"]
    N --> O["Timeout and Output Monitoring"]

    O --> P["Execution Result"]
    P --> Q["Scientific Validation"]
    Q --> R["Execution Report"]

    O --> S["Error Classification"]
    S --> R
```

## 3. Security Controls

| Control | Implementation |
|---|---|
| Containerization | Docker-based execution |
| User privileges | Dedicated non-root UID/GID 10001 |
| Network isolation | Docker network mode `none` |
| Filesystem | Read-only root filesystem |
| Temporary storage | Bounded temporary filesystem |
| Memory | Configurable memory limit; default 128 MB |
| CPU | Configurable CPU limit; default 0.5 cores |
| Processes | Configurable process limit; default 32 |
| Execution timeout | Configurable timeout; default 60 seconds |
| Output size | Bounded stdout and stderr; default 64 KiB |
| Linux capabilities | Dropped capabilities |
| Privilege escalation | `no-new-privileges` |
| Host access | No host directory mounts or Docker socket mount |
| Python isolation | Python isolated mode (`-I`) |

## 4. Scientific Validation

After execution, the trusted host-side validator evaluates candidate output against a predefined scientific benchmark.

For the GC-content benchmark:

- Candidate function: `calculate_gc_content(sequence)`.
- Dataset: 15 scientific test cases.
- Expected outputs: predefined trusted results.
- Validation: numerical tolerance and expected error handling.
- Result: pass/fail outcomes and an aggregate score.

The candidate code does not control the trusted expected results or scoring logic.

## 5. Execution Reporting

The reporting module records:

- Execution success or failure.
- Runtime and timeout information.
- Standard output and error.
- Scientific validation results.
- Resource-limit configuration.
- Error categories and severity.
- Structured JSON reports.

## 6. Security Boundary and Limitations

Docker provides the primary execution isolation boundary. However, containerization is not an absolute security guarantee.

The scientific validation supervisor and candidate code execute within the same container environment. They are not separate containers or independent security boundaries.

Additional limitations include:

- Docker and the host kernel remain part of the trusted computing base.
- Resource limits reduce resource exhaustion risks but do not eliminate every denial-of-service possibility.
- Security depends on correct Docker configuration and host security.
- The sandbox is designed for controlled portfolio experimentation, not as a substitute for a dedicated high-assurance code execution service.

## 7. Reproducibility

Build the sandbox image:

```powershell
docker build -t bio-ai-sandbox:1.0 ./sandbox
```

Run the standard test suite:

```powershell
pytest tests/test_sandbox_executor.py -q
pytest tests/test_scientific_validator.py -q
pytest tests/test_ollama_sandbox_integration.py -q
```

Run the optional Docker timeout security test:

```powershell
$env:RUN_DOCKER_SECURITY_TESTS = "1"
pytest tests/test_scientific_validator.py -q
```

Reset the optional test setting:

```powershell
Remove-Item Env:RUN_DOCKER_SECURITY_TESTS
```
