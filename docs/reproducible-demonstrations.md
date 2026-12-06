# Reproducible Demonstrations

This guide explains how to install, execute, and verify the Computational Biology and AI Evaluation Toolkit.

It provides a reproducible workflow for reviewers, developers, and technical evaluators.

## 1. Prerequisites

- Python 3.14
- Git
- pip
- Windows, Linux, or macOS
- Docker Desktop for sandbox demonstrations
- Ollama for local AI model demonstrations

Docker and Ollama are optional for the core scientific analysis and evaluation workflows.

## 2. Obtain the Project

Clone the repository:

```bash
git clone https://github.com/ishmael853/computational-biology-ai-toolkit.git
cd computational-biology-ai-toolkit
```

Create and activate a virtual environment.

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Linux and macOS:

```bash
python -m venv venv
source venv/bin/activate
```

Install development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

## 3. Inspect the Scientific Datasets

The project includes:

- `data/sample_sequences.fasta` — sample DNA sequences.
- `data/evaluation_dataset.json` — scientific code evaluation cases.
- `data/reasoning_evaluation_dataset.json` — scientific reasoning evaluation cases.
- `examples/external_model_submission.json` — example external model submission.

Inspect the files before running the evaluation workflows.

## 4. Run the Scientific Workflows

Run the following commands from the project root.

### Scientific experiment

```bash
python run_scientific_experiment.py
```

Processes the FASTA dataset, calculates sequence statistics, performs a Mann–Whitney U test, and generates a reproducibility report.

### AI-generated code evaluation

```bash
python run_evaluation.py
```

Evaluates candidate implementations against the trusted scientific reference.

### Benchmark analytics

```bash
python run_benchmark_analytics.py
```

Generates candidate accuracy analytics and performance visualizations.

This script runs directly; it does not provide a command-line help interface.

### Scientific reasoning evaluation

```bash
python run_reasoning_evaluation.py
```

Evaluates scientific explanations using the project's structured reasoning rubric.

### Integrated evaluation

```bash
python run_integrated_evaluation.py
```

Runs code and reasoning evaluation workflows and generates an integrated report.

Candidate-level combined scores require explicit candidate-to-reasoning mappings.

### Evaluation dashboard

```bash
python run_dashboard.py
```

Generates dashboard visualizations and a structured JSON summary.

This script also runs directly rather than providing a command-line help interface.

### External model benchmark

```bash
python run_external_benchmark.py
```

Evaluates a structured external model submission using the configured example submission and reporting workflow.

### Scientific visualizations

```bash
python generate_visualizations.py
```

Generates sequence analysis and scientific visualization outputs.

## 5. Run the Automated Tests

Run the complete test suite:

```bash
pytest -v
```

Run tests with coverage:

```bash
pytest --cov=src/bio_toolkit --cov-report=term-missing
```

Run static analysis:

```bash
ruff check src/bio_toolkit tests
mypy src/bio_toolkit
```

## 6. Optional: Ollama Demonstration

The Ollama integration supports local model response generation and scientific evaluation.

Requirements:

- Ollama installed and running.
- A compatible model downloaded locally.
- The Docker sandbox image built for sandbox-based scientific validation.

Refer to:

- `docs/ollama-integration-workflow.md`
- `sandbox/README.md`

The direct model-response benchmark and the Ollama-to-Docker scientific code validation workflow measure different things. Their scores should not be treated as interchangeable.

## 7. Optional: Docker Sandbox Demonstration

Build the sandbox image:

```bash
docker build -t bio-ai-sandbox:1.0 ./sandbox
```

Verify Docker:

```bash
docker run --rm bio-ai-sandbox:1.0
```

For the sandbox execution architecture, security controls, resource limits, and validation workflow, see:

- `docs/docker-sandbox-architecture.md`
- `sandbox/README.md`

Docker must be running for sandbox-based execution.

## 8. Expected Demonstration Results

The following results were observed during project verification:

| Workflow | Observed result |
|---|---|
| Benchmark analytics | 3 candidates evaluated |
| Trusted reference | 100% accuracy |
| Simulated flawed candidate | 20% accuracy |
| Simulated IUPAC-capable candidate | 100% accuracy |
| Dashboard | 3 code candidates and 3 reasoning cases |
| Mean code accuracy | 73.33% |
| Mean reasoning score | 64.33% |
| Integrated evaluation | 3 code candidates and 3 reasoning cases |
| Candidates with combined scores | 0 |

Reasoning assessment results:

| Case | Score |
|---|---:|
| RE001 — Correct interpretation of GC content | 96% |
| RE002 — Incorrect GC calculation | 39% |
| RE003 — Incomplete experimental methodology | 58% |

These are observed project benchmark results, not guarantees that every environment or future execution will produce identical output.

## 9. Generated Outputs

Most workflows write reports and visualizations to:

```text
outputs/
```

Examples include:

- `scientific_experiment_report.json`
- `evaluation_report.json`
- `benchmark_analytics.json`
- `reasoning_evaluation_report.json`
- `integrated_evaluation_report.json`
- `dashboard_report.json`
- `evaluation_dashboard.png`

**Important:** Several scripts overwrite existing files in `outputs/`. Preserve any reports you want to retain before rerunning those workflows.

Representative historical reports are preserved separately in:

```text
docs/sample-reports/
```

## 10. Interpretation and Reproducibility

The toolkit uses fixed random seeds in supported scientific experiments and records relevant metadata in its reports.

Results should be interpreted within the scope of the available datasets and evaluation methodology.

The benchmark dataset is intentionally limited. Simulated candidate performance is not evidence of external AI model performance, and rubric-based reasoning scores are not independently validated expert judgements.

For additional methodology and limitations, consult the root `README.md`.
