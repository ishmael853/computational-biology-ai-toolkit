
# Ollama-to-Docker Integration Workflow

## 1. Overview

The toolkit integrates a locally hosted Ollama model with a Docker-based scientific code execution environment.

The integration generates Python code, validates its structure, executes it inside a constrained Docker container, evaluates its scientific correctness, and produces a structured execution report.

## 2. End-to-End Workflow

```mermaid
flowchart TD
    A["Scientific Benchmark Request"] --> B["Ollama Sandbox Integration"]
    B --> C["Scientific Code Generation Prompt"]
    C --> D["Ollama Provider"]
    D --> E["Local Ollama Model"]
    E --> F["Generated Model Response"]

    F --> G["JSON Response Parsing"]
    G --> H["Python Source Extraction"]
    H --> I["Source Size Validation"]
    I --> J["AST Validation"]

    J --> K["Required Function Validation<br/>calculate_gc_content(sequence)"]

    K --> L["Sandbox Execution Manager"]
    L --> M["Docker Container"]

    M --> N["Restricted Python Execution"]
    N --> O["Candidate Execution Results"]

    O --> P["Trusted Scientific Validator"]
    P --> Q["15-Case Benchmark Evaluation"]

    Q --> R["Validation Results"]
    R --> S["Structured Execution Reporting"]
    S --> T["JSON Execution Report"]
```

## 3. Integration Components

| Component | Responsibility |
|---|---|
| Ollama Provider | Communicates with the local Ollama API |
| Scientific Prompt | Requests a Python implementation of the benchmark task |
| Response Parser | Extracts generated code from the model response |
| Source Validator | Checks source size and Python AST structure |
| Function Validator | Requires the expected scientific function |
| Sandbox Executor | Runs candidate code through Docker |
| Scientific Validator | Compares candidate results with trusted expected results |
| Execution Reporter | Classifies errors and records validation outcomes |

## 4. Scientific Benchmark

The integration evaluates the generated `calculate_gc_content(sequence)` function.

The benchmark includes 15 test cases covering:

- Typical DNA sequences.
- Sequence normalization.
- IUPAC ambiguity symbols.
- Invalid input handling.
- Empty sequence edge cases.

Expected results and scientific validation logic are controlled by the trusted benchmark implementation rather than the generated candidate code.

## 5. Experimental Result

A successful local integration experiment was conducted using:

| Parameter | Value |
|---|---|
| Provider | Ollama |
| Model | `qwen2.5:1.5b` |
| Execution environment | Docker |
| Benchmark cases | 15 |
| Passed cases | 15 |
| Failed cases | 0 |
| Experimental score | 100% |

The result represents one successful experimental run, not a general guarantee of model performance.

## 6. Security and Reliability

- Generated source code is not executed directly on the Windows host.
- Docker provides the primary execution isolation boundary.
- Candidate code runs without network access.
- Container execution uses resource limits and a non-root account.
- Execution timeouts and output limits are enforced.
- Scientific correctness is assessed using trusted test cases.
- Execution failures are recorded in structured reports.

The supervisor and candidate code share the same Docker container. They do not constitute separate container security boundaries.

## 7. Reproducibility

Start the local Ollama service and ensure the required model is available:

```powershell
ollama list
```

Run the Ollama-to-sandbox integration using the project's integration entry point or Python API.

Run its automated tests:

```powershell
pytest tests/test_ollama_sandbox_integration.py -q
```

Run the complete test suite:

```powershell
pytest
```
