# Computational Biology & AI Evaluation Toolkit

[![CI](https://github.com/ishmael853/computational-biology-ai-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/ishmael853/computational-biology-ai-toolkit/actions/workflows/ci.yml)
![Python 3.14](https://img.shields.io/badge/Python-3.14-blue)
![Tests](https://img.shields.io/badge/Testing-Pytest-green)
![Coverage](https://img.shields.io/badge/Coverage-98%25-brightgreen)
![License](https://img.shields.io/badge/License-Educational%20%2F%20Research-lightgrey)

A Python-based computational biology and scientific AI evaluation toolkit combining biological sequence analysis, statistical computing, scientific reasoning assessment, external model evaluation, and secure execution of AI-generated Python code.

The project explores how structured scientific benchmarks can be used to assess the correctness, reliability, reproducibility, and execution safety of AI-generated scientific solutions.

**Repository:** [github.com/ishmael853/computational-biology-ai-toolkit](https://github.com/ishmael853/computational-biology-ai-toolkit)

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running the Toolkit](#running-the-toolkit)
- [Reproducible Demonstrations](docs/reproducible-demonstrations.md)
- [External AI Model Evaluation](#external-ai-model-evaluation-with-ollama)
- [Docker Execution Sandbox](#docker-execution-sandbox)
- [Benchmark Results](#benchmark-results)
- [Testing and Code Quality](#testing-and-code-quality)
- [Reproducibility](#reproducibility)
- [Scientific Methodology and Limitations](#scientific-methodology-and-limitations)
- [Future Development](#future-development)
- [Author](#author)

## Project Overview

The toolkit integrates computational biology workflows with a scientific AI evaluation framework.

It focuses on five areas:

1. Biological sequence analysis and processing.
2. Statistical analysis and scientific visualization.
3. Automated evaluation of scientific code and model responses.
4. Scientific reasoning assessment and error classification.
5. Sandboxed execution and validation of AI-generated Python code.

The initial scientific benchmark focuses on DNA GC-content calculation, including standard nucleotide sequences, IUPAC ambiguity symbols, input normalization, invalid inputs, and edge cases.

The architecture is designed to support additional scientific evaluation tasks in the future.

## Key Features

### 1. Computational Biology

- DNA nucleotide composition analysis.
- GC-content calculation.
- IUPAC nucleotide ambiguity support.
- FASTA file processing using Biopython.
- Sequence input validation.
- Biological sequence statistics.

### 2. Scientific Data Processing

- Pandas-based data processing.
- NumPy numerical computation.
- Structured scientific experiment reports.
- Reproducibility metadata.
- SHA-256 input file hashing.

### 3. Statistical Analysis

- Welch's t-test.
- Mann–Whitney U test.
- Confidence intervals.
- Cohen's d and Hedges' g.
- Rank-biserial effect size.
- Bootstrap-based uncertainty estimation.

### 4. Scientific Visualization

- GC-content visualizations.
- Nucleotide composition charts.
- Sequence length distributions.
- Benchmark accuracy comparisons.
- Difficulty-level performance analysis.
- Category-level performance analysis.

### 5. AI Scientific Evaluation

- Structured scientific benchmark datasets.
- Trusted reference implementations.
- Automated candidate evaluation.
- Numerical correctness checks.
- Input normalization and validation checks.
- IUPAC ambiguity evaluation.
- External model response evaluation.
- Benchmark analytics and structured JSON reports.

### 6. Scientific Reasoning Assessment

- Scientific correctness assessment.
- Reasoning quality assessment.
- Explanation completeness.
- Reproducibility assessment.
- Scientific error classification.
- Weighted quality scoring.

### 7. Integrated Evaluation

The integrated evaluator brings code correctness and scientific reasoning assessments into one reporting framework.

It supports:

- Code correctness scoring.
- Scientific reasoning scoring.
- Error distribution analysis.
- Explicit candidate-to-assessment mappings.
- Combined quality scoring when valid mappings are available.
- Machine-readable evaluation reports.

Code and reasoning results remain separate when no explicit relationship between a candidate and a reasoning assessment has been established.

### 8. Secure AI-Generated Code Execution

The project includes a Docker-based Python execution environment designed for evaluating generated scientific code.

Execution controls include:

- Non-root execution user.
- Disabled container networking.
- Read-only root filesystem.
- Memory and CPU limits.
- Process limits.
- Restricted temporary storage.
- Dropped Linux capabilities.
- No-new-privileges security option.
- No host project-directory mounts.
- Execution timeouts.
- Bounded standard output and error output.

Scientific validation is performed against trusted test cases outside the generated candidate's control.

## System Architecture

The toolkit separates scientific evaluation, model integration, execution supervision, and reporting.

```text
                 SCIENTIFIC BENCHMARK DATA
                           |
                           v
              +-------------------------+
              |  Benchmark Dataset      |
              +-------------------------+
                           |
              +------------+------------+
              |                         |
              v                         v
     Reference Implementation    External AI Provider
              |                         |
              |                         v
              |                  Generated Response
              |                         |
              |                         v
              |                  Response Evaluation
              |                         |
              |                  Generated Python Code
              |                         |
              |                         v
              |                  Docker Sandbox
              |                         |
              +------------+------------+
                           |
                           v
               Scientific Validation
                           |
                           v
               Execution Reporting
                           |
                           v
              Benchmark and Analytics
                           |
                           v
                JSON Reports and
                 Visualizations
```

The scientific reasoning evaluator operates alongside code evaluation. Integrated reporting combines the results only when explicit candidate-to-assessment relationships are provided.

## Technology Stack

| Technology | Application |
|---|---|
| Python 3.14 | Core implementation |
| Biopython | Biological sequence processing |
| NumPy | Numerical computation |
| Pandas | Scientific data processing |
| SciPy | Statistical analysis |
| Matplotlib | Scientific visualization |
| Pytest | Automated testing |
| Ruff | Formatting and linting |
| Mypy | Static type checking |
| Ollama | Local AI model integration |
| Docker | Isolated code execution |
| JSON | Benchmark datasets and reports |
| Git and GitHub | Version control and CI |

## Project Structure

```text
computational-biology-ai-toolkit/
|
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── data/
│   ├── evaluation datasets
│   ├── reasoning datasets
│   └── biological sequence data
│
├── examples/
│   └── external_model_submission.json
│
├── outputs/
│   ├── benchmark_analytics.json
│   ├── evaluation_report.json
│   ├── external_model_evaluation_report.json
│   ├── integrated_evaluation_report.json
│   ├── reasoning_evaluation_report.json
│   ├── scientific_experiment_report.json
│   ├── ollama_evaluation_report.json
│   ├── ollama_evaluation_report_v2.json
│   └── scientific visualizations
│
├── sandbox/
│   ├── Dockerfile
│   └── README.md
│
├── src/
│   └── bio_toolkit/
│       ├── sequence_analyzer.py
│       ├── ai_candidate.py
│       ├── ai_candidate_iupac.py
│       ├── data_processor.py
│       ├── statistics.py
│       ├── visualization.py
│       ├── reporting.py
│       ├── reference.py
│       ├── benchmark_dataset.py
│       ├── benchmark_analytics.py
│       ├── evaluation.py
│       ├── reasoning_evaluator.py
│       ├── integrated_evaluator.py
│       ├── dashboard.py
│       ├── external_model_evaluator.py
│       ├── external_benchmark_runner.py
│       ├── ollama_provider.py
│       ├── ollama_benchmark_runner.py
│       ├── ollama_sandbox_integration.py
│       ├── sandbox_config.py
│       ├── sandbox_executor.py
│       ├── scientific_validator.py
│       └── execution_reporting.py
│
├── tests/
│
├── generate_visualizations.py
├── run_scientific_experiment.py
├── run_evaluation.py
├── run_benchmark_analytics.py
├── run_reasoning_evaluation.py
├── run_integrated_evaluation.py
├── run_dashboard.py
├── run_external_benchmark.py
│
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── pytest.ini
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/ishmael853/computational-biology-ai-toolkit.git
cd computational-biology-ai-toolkit
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install dependencies

For normal toolkit usage:

```bash
python -m pip install -r requirements.txt
```

For development, testing, linting, and type checking:

```bash
python -m pip install -r requirements-dev.txt
```

### 4. Optional Docker setup

Docker is required for sandboxed code execution.

Install and start Docker Desktop, then build the execution image:

```bash
docker build -t bio-ai-sandbox:1.0 ./sandbox
```

Verify Docker is available:

```bash
docker run --rm hello-world
```

Refer to [sandbox/README.md](sandbox/README.md) for the sandbox configuration and security details.

## Running the Toolkit

Run automated tests:

```bash
pytest -v
```

Generate scientific visualizations:

```bash
python generate_visualizations.py
```

Run a reproducible scientific experiment:

```bash
python run_scientific_experiment.py
```

Run AI scientific code evaluation:

```bash
python run_evaluation.py
```

Generate benchmark analytics:

```bash
python run_benchmark_analytics.py
```

Evaluate scientific reasoning:

```bash
python run_reasoning_evaluation.py
```

Run integrated evaluation:

```bash
python run_integrated_evaluation.py
```

Generate the evaluation dashboard:

```bash
python run_dashboard.py
```

Run the external model benchmark runner:

```bash
python run_external_benchmark.py
```

The external benchmark runner uses the project's configured submission and reporting workflow. Refer to the example submission in `examples/` and the runner implementation for its expected input format.
For a step-by-step guide covering installation, demonstrations, expected results, testing, and optional integrations, see the [Reproducible Demonstrations Guide](docs/reproducible-demonstrations.md).

## External AI Model Evaluation with Ollama

The toolkit supports evaluation of responses from locally hosted AI models through Ollama.

### Integration details

| Property | Configuration |
|---|---|
| Provider | Ollama |
| Tested model | `qwen2.5:1.5b` |
| API | Ollama HTTP API |
| Communication | Python standard library HTTP |
| Response format | Structured JSON |
| Benchmark size | 15 scientific test cases |

### Setup

Install Ollama from:

https://ollama.com/

Download the tested model:

```powershell
ollama pull qwen2.5:1.5b
```

Check installed models:

```powershell
ollama list
```

### Run the direct model-response benchmark

From the project root:

```powershell
python -c "from pathlib import Path; from src.bio_toolkit.ollama_benchmark_runner import run_ollama_benchmark; report = run_ollama_benchmark(output_path=Path('outputs/ollama_evaluation_report_v2.json')); print(report['summary'])"
```

The benchmark submits scientific questions to the local model, evaluates its structured responses against the reference dataset, and saves a JSON report.

### Direct response evaluation results

Experimental evaluation of `qwen2.5:1.5b` on December 4, 2026:

| Prompt version | Passed | Failed | Accuracy |
|---|---:|---:|---:|
| v1 | 2 | 13 | 13.33% |
| v2 | 1 | 14 | 6.67% |

The v2 report records all 15 submitted responses.

The results demonstrate limitations in numerical GC-content calculations, IUPAC ambiguity handling, input validation, and error classification.

These are experimental observations from one model and a small benchmark. They should not be generalized to all AI models.

### Ollama-to-Docker code evaluation

A separate integration connects the Ollama provider to the Docker execution and scientific validation pipeline.

The workflow is:

1. Generate Python code using Ollama.
2. Parse and validate the generated response.
3. Check the expected function interface.
4. Execute candidate code in the Docker sandbox.
5. Evaluate the candidate against the scientific benchmark.
6. Generate a structured execution report.

A successful experimental run achieved **15/15 passing scientific test cases (100%)**.

This result measures generated code passing the supplied execution benchmark. It is not the same as the direct model-response accuracy reported above.

## Docker Execution Sandbox

The project includes a Docker-based execution manager for untrusted, AI-generated Python code.

### Execution architecture

```text
AI-Generated Python Code
          |
          v
   Source Validation
          |
          v
   Execution Manager
          |
          v
    Docker Container
          |
          v
 Scientific Test Cases
          |
          v
 Scientific Validator
          |
          v
 Structured Execution Report
```

### Security controls

| Control | Configuration |
|---|---|
| Execution identity | Non-root user, UID 10001 |
| Networking | Disabled |
| Root filesystem | Read-only |
| Default memory limit | 128 MB |
| Default CPU limit | 0.5 cores |
| Process limit | 32 |
| Temporary storage | Restricted tmpfs |
| Linux capabilities | Dropped |
| Privilege escalation | Disabled |
| Host project mounts | Not provided |
| Execution timeout | Enforced |
| Output collection | Bounded |

The execution manager also classifies failures, including syntax errors, runtime errors, timeouts, memory limits, process limits, output limits, and scientific validation failures.

### Security considerations

Docker isolation reduces the risks associated with executing generated code, but it is not an absolute security guarantee.

The candidate and its validation supervisor operate within the same container security boundary. They do not run in separate containers or independent security domains.

The sandbox should therefore be treated as a controlled evaluation environment, not as a substitute for a dedicated high-assurance hostile-code execution service.

Additional implementation details are documented in [sandbox/README.md](sandbox/README.md).

## Benchmark Results

### Scientific code benchmark

The current DNA GC-content benchmark contains 15 hand-authored test cases covering:

- Typical DNA sequences.
- Lowercase input normalization.
- IUPAC ambiguity symbols.
- Invalid nucleotide input.
- Empty sequences.
- Edge cases.
- Input validation.

The local reference and simulated candidate results are:

| Candidate implementation | Passed | Failed | Accuracy |
|---|---:|---:|---:|
| Trusted reference implementation | 15 | 0 | 100% |
| Simulated flawed AI candidate | 3 | 12 | 20% |
| Simulated IUPAC-capable candidate | 15 | 0 | 100% |

These results measure performance on the supplied benchmark, not general scientific competence.

### Scientific reasoning assessments

The current illustrative reasoning dataset contains three assessments:

| Assessment | Score | Quality band |
|---|---:|---|
| RE001 | 96% | Excellent |
| RE002 | 39% | Poor |
| RE003 | 58% | Poor |

Average reasoning score: **64.33%**.

The reasoning assessments are scored separately from code candidates unless explicit mappings are provided.

### Test and coverage snapshot

At the completion of the sandbox integration and security verification stage:

- 528 automated tests passed.
- 1 optional Docker security test was skipped in the standard test run.
- Overall test coverage was approximately 98%.

These figures describe a development snapshot and may change as the project evolves.

## Testing and Code Quality

The project uses automated quality checks to help maintain reliability.

Run the test suite with coverage:

```bash
pytest --cov=src.bio_toolkit --cov-report=term-missing
```

Check formatting:

```bash
ruff format --check src tests *.py
```

Run lint checks:

```bash
ruff check src tests *.py
```

Run static type checks:

```bash
mypy src/bio_toolkit
```

### Continuous Integration

GitHub Actions runs the quality and testing workflow on pushes and pull requests targeting `main`.

The CI workflow checks:

1. Python 3.14 environment setup.
2. Dependency installation.
3. Ruff formatting.
4. Ruff linting.
5. Mypy static type checking.
6. Pytest automated tests.
7. Minimum coverage requirement of 95%.

[View GitHub Actions](https://github.com/ishmael853/computational-biology-ai-toolkit/actions)

### Optional Docker security test

The infinite-loop timeout integration test is opt-in.

On Windows PowerShell:

```powershell
$env:RUN_DOCKER_SECURITY_TESTS = "1"
pytest tests/test_scientific_validator.py -q
Remove-Item Env:RUN_DOCKER_SECURITY_TESTS
```

Docker must be running for this test.

## Reproducibility

The toolkit generates structured JSON reports containing relevant evaluation metadata and results.

Depending on the evaluation workflow, reports may include:

- Model provider and model name.
- Prompt version.
- Dataset name and version.
- Evaluation timestamp.
- Python version.
- Test case results.
- Category and difficulty scores.
- Execution outcomes.
- Error classifications.
- Resource configuration.

Scientific experiment reporting also supports input hashing and reproducibility metadata.

Generated reports are stored in `outputs/` for inspection and comparison.

## Scientific Methodology and Limitations

The project is an evolving scientific software and AI evaluation portfolio project. Its results should be interpreted within the scope of its current datasets and methodology.

Important limitations include:

- The DNA benchmark is a small, hand-authored dataset of 15 cases.
- Simulated candidate results are not evidence of external AI model performance.
- Direct Ollama experiments cover one small local model and a limited dataset.
- Prompt versions are experimental configurations, not independent scientific replications.
- Scientific reasoning scores are illustrative rubric assessments and have not been independently validated by domain experts.
- Candidate-level combined scores require explicit candidate-to-reasoning mappings.
- IUPAC ambiguity GC estimates assume equal probability among the bases represented by each ambiguity symbol.
- Sample DNA sequences are synthetic and are not experimental biological observations.
- Statistical significance does not necessarily imply biological significance.
- Docker reduces execution risk but does not guarantee complete isolation from every possible attack.

The project retains unsuccessful experimental results rather than manually altering them to improve reported performance.

## Future Development

Potential extensions include:

- Larger and more diverse biological benchmark datasets.
- Additional biological sequence analysis workflows.
- Expert-reviewed scientific reasoning rubrics.
- Evaluation of additional external AI providers and models.
- Repeated benchmark runs for stronger experimental comparisons.
- More extensive sandbox threat modelling and isolation testing.
- Additional scientific validation tasks beyond DNA GC-content calculation.

## Author

**Ishmael Mogwasi**

BSc Computer Science
Kisii University

- GitHub: [github.com/ishmael853](https://github.com/ishmael853)
- LinkedIn: [linkedin.com/in/ishmael-mogwasi-96986a333](https://linkedin.com/in/ishmael-mogwasi-96986a333)

---

*Developed as a computational biology, scientific Python, and AI evaluation portfolio project.*