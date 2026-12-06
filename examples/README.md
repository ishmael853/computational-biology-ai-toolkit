
# Developer Integration Examples

This directory contains practical examples demonstrating how to integrate the Computational Biology and AI Evaluation Toolkit into external Python applications and scientific AI workflows.

## Available Examples

| Example | Description |
|---|---|
| `configure_logging.py` | Configure toolkit logging in an external application. |
| `run_benchmark.py` | Run the scientific evaluation benchmark using a local Ollama model. |
| `custom_dataset.py` | Create, save, and validate a custom evaluation dataset. |
| `process_report.py` | Evaluate an external model submission and process its report. |
| `external_model_submission.json` | Example external model submission. |

## Requirements

- Python 3.11 or later.
- The Computational Biology and AI Evaluation Toolkit installed.
- Ollama installed and running for the Ollama benchmark example.
- The `qwen2.5:1.5b` model available locally for the supplied Ollama example.

## Installation

From the project root, activate your virtual environment and install the project:

```powershell
python -m pip install -e .
```

## Running the Examples

Run commands from the project root directory.

### 1. Configure Logging

```powershell
python examples/configure_logging.py
```

Demonstrates application-level logging through the public `configure_logging()` API.

### 2. Run an Ollama Benchmark

Make sure Ollama is running and the model is available:

```powershell
ollama pull qwen2.5:1.5b
```

Run:

```powershell
python examples/run_benchmark.py
```

The evaluation report is saved to:

`outputs/examples/ollama_benchmark_report.json`

### 3. Create a Custom Dataset

```powershell
python examples/custom_dataset.py
```

This creates and validates a custom scientific evaluation dataset.

Output:

`outputs/examples/custom_dataset.json`

### 4. Evaluate an External Model Submission

```powershell
python examples/process_report.py
```

This evaluates the supplied `external_model_submission.json` against the toolkit's default evaluation dataset.

Output:

`outputs/examples/external_model_report.json`

## Custom Dataset Structure

Each dataset must contain:

- `dataset_name`
- `dataset_version`
- `test_cases`

Every test case must contain:

- `id`
- `name`
- `description`
- `category`
- `difficulty`
- `sequence`

Each test case must define exactly one expected outcome:

- `expected` for a numerical reference result.
- `expected_exception` for an expected exception classification.

Supported difficulty levels:

- `beginner`
- `intermediate`
- `advanced`

## External Model Submission Format

External models submit structured JSON containing `model_metadata` and `responses`.

Example:

```json
{
    "model_metadata": {
        "provider": "Example Provider",
        "model_name": "Example Scientific Model",
        "model_version": "1.0",
        "prompt_version": "1.0"
    },
    "responses": [
        {
            "case_id": "DNA001",
            "answer": 50.0
        },
        {
            "case_id": "DNA008",
            "error_type": "ValueError"
        }
    ]
}
```

Required metadata fields:

- `provider`
- `model_name`
- `prompt_version`

Each response must contain a valid `case_id` and exactly one of:

- `answer`
- `error_type`

Responses are matched against benchmark cases by their IDs. Missing responses are reported as failures.

## Evaluation Reports

Evaluation reports include:

- Model and evaluation metadata.
- Total, passed, and failed test counts.
- Overall score percentage.
- Category-level scores.
- Difficulty-level scores.
- Individual test results.
- Missing response information.

## Important Notes

- Run examples from the project root.
- Generated reports are written under `outputs/examples/`.
- Keep API keys and other credentials out of source code and version control.
- The external model evaluator evaluates submitted answers; it does not execute model-generated code.
- The Ollama benchmark also evaluates structured answers without executing generated code.
- The supplied external submission is illustrative and is not a claim of actual model performance.

## Further Documentation

See the main project [README](../README.md) for installation instructions, configuration, the public Python API, architecture, and testing information.
