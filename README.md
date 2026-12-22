
# Computational Biology & AI Evaluation Toolkit

[![CI](https://github.com/ishmael853/computational-biology-ai-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/ishmael853/computational-biology-ai-toolkit/actions/workflows/ci.yml)
![Python 3.14](https://img.shields.io/badge/Python-3.14-blue)
![License](https://img.shields.io/badge/License-MIT-green)

A Python-based computational biology and scientific AI evaluation platform for validating scientific computations, benchmarking AI-generated answers, comparing model performance, and assessing provider reliability.

The toolkit combines deterministic scientific evaluation, structured benchmark reporting, provider-independent AI interfaces, repeatability analysis, and isolated execution of generated Python code.

---

## Table of Contents

- [Overview](#overview)
- [Core Capabilities](#core-capabilities)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Environment Configuration](#environment-configuration)
- [Python Public API](#python-public-api)
- [Provider Readiness Diagnostics](#provider-readiness-diagnostics)
- [Command-Line Interface](#command-line-interface)
- [Scientific Evaluation](#scientific-evaluation)
- [AI Benchmarking](#ai-benchmarking)
- [AI Model Comparison](#ai-model-comparison)
- [Benchmark Repeatability](#benchmark-repeatability)
- [Secure Code Execution](#secure-code-execution)
- [Testing and Quality Assurance](#testing-and-quality-assurance)
- [Continuous Integration](#continuous-integration)
- [Development Roadmap](#development-roadmap)

---

## Overview

The Computational Biology & AI Evaluation Toolkit is designed to evaluate the reliability of scientific computations and AI-assisted scientific reasoning.

It provides a reproducible evaluation environment where reference implementations, candidate algorithms, and AI-generated responses can be assessed against structured scientific datasets.

The project currently focuses on DNA GC-content calculation and scientific reasoning evaluation.

Its architecture separates scientific evaluation from AI provider integration, allowing the evaluation workflow to remain independent of a particular model backend.

### Project Objectives

- Validate computational biology algorithms against reference results.
- Evaluate AI-generated scientific answers using structured datasets.
- Compare the performance of different AI models.
- Measure consistency across repeated benchmark executions.
- Track execution metadata and provider errors.
- Check provider connectivity and model availability before benchmarking.
- Execute generated Python code in a restricted environment.
- Produce structured reports suitable for inspection and reproducibility.

---

## Core Capabilities

| Capability | Description |
|---|---|
| Scientific validation | Tests candidate scientific algorithms against reference results |
| DNA GC-content evaluation | Evaluates DNA sequences, including supported IUPAC ambiguity symbols |
| AI benchmarking | Evaluates model-generated responses against expected scientific answers |
| Provider abstraction | Separates benchmark logic from provider-specific implementation |
| Model comparison | Compares multiple AI benchmark reports |
| Repeatability analysis | Evaluates consistency across repeated benchmark runs |
| Readiness diagnostics | Checks provider availability and requested model availability |
| Execution metadata | Records provider, model, timing, and execution information |
| Structured reporting | Produces machine-readable benchmark and evaluation results |
| Secure execution | Runs candidate Python code in an isolated Docker environment |
| Automated testing | Uses pytest, coverage, Ruff, and MyPy |

---

## Architecture

The toolkit uses a modular architecture with separate components for scientific evaluation, AI integration, execution, reporting, and command-line operations.

```text
                 ┌─────────────────────────────┐
                 │       CLI / Public API      │
                 └──────────────┬──────────────┘
                                │
             ┌──────────────────┼──────────────────┐
             │                  │                  │
             ▼                  ▼                  ▼
    Scientific Evaluation   AI Benchmarking   Provider Diagnostics
             │                  │                  │
             ▼                  ▼                  ▼
      Reference Dataset    Provider Factory   Readiness Interface
             │                  │                  │
             ▼                  ▼                  ▼
      Scientific Tests     AI Provider       Ollama Readiness
             │                  │                  │
             ▼                  ▼                  ▼
       Validation         Model Responses    Service / Model Status
             │                  │
             └──────────────────┼──────────────────┘
                                │
                                ▼
                      Structured Reports
                                │
                                ▼
                     Comparison / Analysis
                                │
                                ▼
                      Repeatability Reports
```

### Architectural Principles

1. **Separation of concerns:** Scientific evaluation, AI integration, and execution are maintained as separate responsibilities.
2. **Provider abstraction:** Benchmark code uses a standardized provider interface.
3. **Reproducibility:** Dataset versions, model identities, execution metadata, and benchmark results are recorded.
4. **Validation:** Inputs and benchmark reports are checked before analysis.
5. **Security:** AI-generated code is executed in a restricted Docker environment.
6. **Testability:** External services are isolated from deterministic automated tests wherever possible.

---

## Project Structure

The main source and test organization is:

```text
computational-biology-ai-toolkit/
│
├── src/
│   └── bio_toolkit/
│       ├── __init__.py
│       ├── config.py
│       ├── logging_config.py
│       ├── benchmark_dataset.py
│       ├── benchmark_integrity.py
│       ├── evaluation.py
│       ├── dashboard.py
│       ├── external_model_evaluator.py
│       ├── external_benchmark_runner.py
│       ├── ai_benchmark_runner.py
│       ├── ai_model_comparison.py
│       ├── ai_benchmark_repeatability.py
│       ├── provider_interface.py
│       ├── provider_factory.py
│       ├── ollama_readiness.py
│       ├── ollama_adapter.py
│       ├── ollama_provider.py
│       ├── ollama_benchmark_runner.py
│       ├── ollama_sandbox_integration.py
│       ├── scientific_validator.py
│       ├── sandbox_executor.py
│       ├── sandbox_config.py
│       └── cli.py
│
├── tests/
│   ├── test_ai_benchmark_runner.py
│   ├── test_ai_model_comparison.py
│   ├── test_ai_benchmark_repeatability.py
│   ├── test_benchmark_integrity.py
│   ├── test_cli.py
│   ├── test_ollama_adapter.py
│   ├── test_ollama_readiness.py
│   ├── test_provider_factory.py
│   └── ...
│
├── data/
│   └── evaluation_dataset.json
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── .env.example
├── .gitignore
├── Dockerfile
├── pyproject.toml
├── README.md
└── ...
```

The structure above highlights the main architecture. Additional modules, test files, reports, and visualization scripts are maintained in the repository.

---

## Requirements

- Python 3.14 or compatible supported interpreter
- pip
- Git
- Docker Desktop or Docker Engine for sandbox execution
- Ollama for local AI model benchmarking

The scientific evaluation and deterministic automated tests do not require a running AI model.

---

## Installation

### 1. Clone the repository

```powershell
git clone https://github.com/ishmael853/computational-biology-ai-toolkit.git
cd computational-biology-ai-toolkit
```

### 2. Create a virtual environment

```powershell
python -m venv venv
```

### 3. Activate the environment

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### 5. Install the project

```powershell
pip install -e ".[dev]"
```

### Optional persistence support

Install development and persistence dependencies with:

```powershell
pip install -e ".[dev,persistence]"
```

For deployments requiring only persistence:

```powershell
pip install -e ".[persistence]"
```

---

## Environment Configuration

The project supports environment-based configuration through a `.env` file.

Create a local configuration file from the example:

```powershell
Copy-Item .env.example .env
```

Example configuration:

```dotenv
APP_ENV=development

AI_PROVIDER=ollama

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:1.5b
OLLAMA_TIMEOUT=120

LOG_LEVEL=INFO
```

### Configuration Variables

| Variable | Purpose |
|---|---|
| `APP_ENV` | Application environment |
| `AI_PROVIDER` | Configured AI provider |
| `OLLAMA_BASE_URL` | Ollama service endpoint |
| `OLLAMA_MODEL` | Default model used for AI evaluation |
| `OLLAMA_TIMEOUT` | Request timeout |
| `LOG_LEVEL` | Application logging level |

Keep `.env` out of version control. Use `.env.example` to document configuration without exposing local credentials or environment-specific values.

---

## Python Public API

The package exposes selected functionality through `bio_toolkit`.

### Import the public API

```python
from bio_toolkit import (
    ProviderReadiness,
    check_provider_readiness,
    configure_logging,
    run_ollama_benchmark,
)
```

### Configure logging

```python
from bio_toolkit import configure_logging

configure_logging()
```

Application logging can be configured using the project's environment settings.

### Run a scientific AI benchmark

```python
from bio_toolkit import run_ollama_benchmark

report = run_ollama_benchmark()

print(report)
```

The benchmark evaluates model responses against the configured scientific evaluation dataset.

### Check provider readiness

```python
from bio_toolkit import check_provider_readiness

readiness = check_provider_readiness()

print(readiness.status)
print(readiness.service_available)
print(readiness.model_available)
print(readiness.message)
```

The readiness function checks the configured provider and model without generating AI content.

It accepts optional overrides:

```python
readiness = check_provider_readiness(
    model_name="qwen2.5:1.5b",
    timeout=30,
)
```

The returned value is a `ProviderReadiness` object.

---

## Provider Readiness Diagnostics

Provider readiness diagnostics help determine whether an AI provider is operational before a benchmark begins.

The readiness check distinguishes between:

- A provider service that is reachable and has the requested model.
- A provider service that is reachable but does not have the requested model.
- A provider service that cannot be reached or returns an invalid readiness response.

### Readiness statuses

| Status | Meaning |
|---|---|
| `ready` | Provider service is available and the requested model is installed |
| `degraded` | Provider service is available, but the requested model is not installed |
| `unavailable` | Provider service cannot be reached or its readiness response is invalid |

### Structured readiness result

The `ProviderReadiness` data structure contains:

- `provider`
- `model_name`
- `status`
- `service_available`
- `model_available`
- `message`

The readiness check does not generate model output, execute benchmark cases, or measure scientific accuracy.

A `ready` status confirms service and model availability only. It is not evidence that the model produces scientifically correct answers.

### Ollama readiness implementation

The Ollama readiness implementation queries the service's model inventory endpoint:

```text
GET /api/tags
```

It checks whether the configured model is listed among the installed models.

---

## Command-Line Interface

The project provides the `bio-benchmark` command-line interface.

### Check provider health

```powershell
bio-benchmark health
```

The command prints a JSON diagnostic result containing provider identity, model identity, readiness status, service availability, model availability, and a diagnostic message.

Example:

```json
{
    "provider": "Ollama",
    "model_name": "qwen2.5:1.5b",
    "status": "ready",
    "service_available": true,
    "model_available": true,
    "message": "Ollama service is available and the requested model is installed."
}
```

The model name and timeout can be overridden using the global options before the subcommand:

```powershell
bio-benchmark --model qwen2.5:1.5b --timeout 30 health
```

Exit codes:

| Exit code | Meaning |
|---|---|
| `0` | Provider is ready |
| `1` | Provider is degraded, unavailable, or the readiness check failed |

The health command does not generate AI content or run benchmark cases.

### Run a benchmark

```powershell
bio-benchmark
```

The benchmark command uses the configured provider and model settings.

### Run repeatability analysis

```powershell
bio-benchmark repeatability --help
```

Use the command help to inspect the supported repeatability arguments and report options.

### Inspect command options

```powershell
bio-benchmark --help
```

---

## Scientific Evaluation

The scientific evaluation component uses structured datasets and reference results to assess computational correctness.

### Current scientific focus

The evaluation dataset includes DNA GC-content test cases.

GC content is calculated as:

\[
GC(\%) = \frac{G+C}{A+T+G+C}\times 100
\]

For sequences containing supported IUPAC ambiguity symbols, the expected calculation uses the defined interpretation of those symbols in the evaluation dataset.

### Evaluation workflow

1. Load the versioned evaluation dataset.
2. Validate dataset structure and integrity.
3. Load or define the candidate implementation.
4. Execute the scientific test cases.
5. Compare actual results against expected values.
6. Produce a structured validation report.

### Evaluation considerations

- Input validation
- Numerical tolerance
- Ambiguous nucleotide handling
- Reference-result correctness
- Reproducibility
- Error reporting

---

## AI Benchmarking

The AI benchmark runner evaluates model-generated responses against the scientific evaluation dataset.

The benchmark architecture separates model interaction from evaluation logic.

### Benchmark workflow

1. Load the evaluation dataset.
2. Initialize the configured AI provider.
3. Submit scientific prompts to the provider.
4. Collect generated responses.
5. Evaluate responses against expected results.
6. Record execution metadata.
7. Generate a structured report.

### Execution metadata

Benchmark execution records relevant information such as:

- Provider identity
- Model identity
- Prompt version
- Execution duration
- Number of submitted cases
- Number of successful generations
- Provider errors
- Dataset case count

This information supports analysis of model performance and operational reliability.

### Provider abstraction

The provider interface defines a standardized generation contract.

The principal components are:

- `GenerationRequest`
- `GenerationResponse`
- `AIProvider`
- `AIProviderError`
- `ProviderReadiness`

The provider factory selects the configured provider adapter.

This architecture is intended to prevent provider-specific implementation details from spreading into the scientific evaluation and benchmark logic.

---

## AI Model Comparison

The model comparison component analyzes multiple AI benchmark reports.

It supports structured comparison of model performance and execution characteristics.

Comparison data includes:

- Provider identity
- Model identity
- Dataset identity and version
- Scientific evaluation results
- Successful generations
- Provider errors
- Execution duration

The comparison workflow validates report structure and consistency before calculating comparison results.

This helps distinguish scientific performance from operational performance.

---

## Benchmark Repeatability

A single benchmark execution provides only one observation of model behavior.

The repeatability component evaluates multiple executions to measure how consistently a model performs across repeated runs.

### Analysis areas

- Overall accuracy statistics
- Per-case consistency
- Variation in benchmark scores
- Operational reliability
- Successful generation rates
- Provider error patterns
- Execution variability

### Why repeatability matters

AI-generated responses can vary between runs, even when the model, dataset, and prompt remain unchanged.

Repeated evaluation provides additional evidence about the stability of model performance.

The repeatability analysis complements individual benchmark reports; it does not replace scientific validation.

---

## Secure Code Execution

The toolkit includes a Docker-based execution environment for evaluating candidate Python code.

Generated code is untrusted and must not be executed directly in the main application process.

### Sandbox security controls

The sandbox is configured with restrictions including:

- Non-root execution
- Network isolation
- Memory limits
- CPU limits
- Process limits
- Read-only filesystem
- Restricted temporary storage
- Dropped Linux capabilities
- No-new-privileges security setting
- No Docker socket or host directory mounts

The execution environment is designed to reduce the risk of resource exhaustion and unauthorized access.

### Scientific validation workflow

1. Receive candidate Python source.
2. Validate source size and input constraints.
3. Prepare the isolated execution environment.
4. Execute the candidate against scientific test cases.
5. Collect execution results.
6. Compare results with reference values.
7. Produce a structured scientific validation report.

Docker must be available for sandbox execution.

---

## Testing and Quality Assurance

The project uses automated tests to verify scientific evaluation, provider integration, reporting, and command-line behavior.

### Run the test suite

```powershell
python -m pytest
```

### Run tests with coverage

```powershell
python -m pytest --cov=bio_toolkit --cov-report=term-missing
```

### Run focused readiness tests

```powershell
python -m pytest tests\test_ollama_readiness.py -q
```

### Run provider tests

```powershell
python -m pytest tests\test_provider_factory.py tests\test_ollama_adapter.py -q
```

### Run CLI tests

```powershell
python -m pytest tests\test_cli.py -q
```

### Format check

```powershell
ruff format --check .
```

### Lint check

```powershell
ruff check .
```

### Static type checking

```powershell
mypy src\bio_toolkit
```

The test suite includes deterministic tests for provider readiness, including available services, missing models, malformed responses, timeouts, and connection failures.

Live service checks should be treated separately from deterministic automated tests.

---

## Continuous Integration

The GitHub Actions workflow provides automated quality checks.

The CI pipeline includes:

- Python environment setup
- Dependency installation
- Dependency security auditing
- Ruff formatting verification
- Ruff linting
- MyPy static type checking
- Pytest execution
- Coverage threshold enforcement
- Dataset integrity verification
- Package and wheel validation

Workflow:

[View GitHub Actions](https://github.com/ishmael853/computational-biology-ai-toolkit/actions)

---

## Development Roadmap

Potential future improvements include:

- Additional computational biology datasets.
- More scientific domains and evaluation metrics.
- Additional AI provider adapters.
- Expanded model comparison analytics.
- Richer benchmark visualization.
- More extensive scientific validation scenarios.
- Additional security and execution monitoring.

Provider readiness diagnostics, AI model comparison, and repeated benchmark analysis are implemented capabilities and are not listed as outstanding roadmap items.

---

## Limitations

- Current scientific evaluation coverage is focused on the datasets included in the repository.
- AI benchmark results depend on the configured provider, model, prompts, and execution environment.
- Provider readiness confirms connectivity and model availability, not scientific correctness.
- Local AI benchmarking requires the configured provider service to be running.
- Docker is required for isolated candidate-code execution.
- Benchmark results should be interpreted in the context of dataset coverage and repeated observations.

---

## License

This project is distributed under the MIT License.

---

## Author

**Ishmael Mogwasi**

GitHub: [github.com/ishmael853](https://github.com/ishmael853)

Project repository: [computational-biology-ai-toolkit](https://github.com/ishmael853/computational-biology-ai-toolkit)
