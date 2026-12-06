
# AI Evaluation Pipeline

## 1. Overview

This diagram illustrates how the toolkit evaluates AI-generated scientific responses and reasoning, then aggregates the results into structured benchmark reports.

## 2. Evaluation Workflow

```mermaid
flowchart TD
    A["AI Model Provider<br/>Ollama / External Model"] --> B["Model Response"]
    C["External Submission<br/>JSON File"] --> D["Submission Loader"]

    B --> E["Response Parser"]
    D --> E

    E --> F["Response Validation"]
    F --> G["Scientific Answer Evaluation"]

    G --> H["Correctness Checks"]
    G --> I["Input Validation Checks"]
    G --> J["Edge Case Evaluation"]

    K["Scientific Reasoning Responses"] --> L["Reasoning Evaluator"]
    L --> M["Reasoning Rubric Assessment"]

    H --> N["Evaluation Results"]
    I --> N
    J --> N
    M --> O["Reasoning Results"]

    N --> P["Integrated Evaluation"]
    O --> P

    P --> Q["Benchmark Analytics"]
    Q --> R["Structured JSON Reports"]
    Q --> S["Performance Visualizations"]
```

## 3. Evaluation Dimensions

| Dimension | Purpose |
|---|---|
| Response Parsing | Extracts structured answers from model submissions |
| Scientific Correctness | Checks answers against trusted expected results |
| Input Validation | Evaluates handling of invalid and malformed inputs |
| Edge Cases | Tests boundary conditions and unusual inputs |
| Reasoning Assessment | Evaluates scientific explanations against a rubric |
| Integrated Evaluation | Combines code and reasoning scores when linked |
| Benchmark Analytics | Aggregates results across test cases |
| Reporting | Produces machine-readable evaluation reports |

## 4. Important Distinction

The direct response evaluation pipeline assesses structured model answers. It does not execute generated Python source code.

Generated Python code follows a separate execution workflow documented in the Docker sandbox architecture.

## 5. Evaluation Principles

- Use predefined benchmark datasets and trusted expected results.
- Apply consistent evaluation criteria across model submissions.
- Preserve failed cases for analysis.
- Report missing and invalid responses explicitly.
- Keep scientific correctness separate from reasoning quality.
- Avoid claiming combined scores when code and reasoning submissions are not linked.
