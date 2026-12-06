# Computational Biology & AI Toolkit — System Architecture

## 1. High-Level Architecture

This diagram illustrates the major components of the toolkit and how data flows between them.

```mermaid
flowchart TD
    A["Input Data<br/>DNA Sequences / Benchmark Dataset"] --> B["Sequence Analysis"]
    A --> C["Data Processing"]

    B --> D["Scientific Analysis"]
    C --> D

    D --> E["Statistical Evaluation"]
    D --> F["Scientific Visualization"]

    G["AI Model Providers<br/>Ollama / External Submissions"] --> H["AI Evaluation Engine"]
    G --> M["Ollama-Sandbox Integration"]
    M --> N["Docker Sandbox"]
    N --> O["Scientific Code Validation"]
    O --> P["Execution Reporting"]

    H --> I["Response Evaluation"]
    H --> J["Reasoning Evaluation"]

    I --> K["Integrated Evaluation"]
    J --> K

    K --> L["Benchmark Analytics"]

    E --> R["Reports and Outputs"]
    F --> R
    L --> R
    P --> R

    R --> Q["JSON Reports / Charts / Dashboard"]
```

## 2. Core Components

| Component | Responsibility |
|---|---|
| Sequence Analyzer | DNA sequence parsing and nucleotide analysis |
| Data Processor | Scientific data preparation and transformation |
| Statistics Engine | Statistical tests, confidence intervals and effect sizes |
| Visualization Engine | Scientific plots and evaluation charts |
| AI Evaluation Engine | Evaluation of AI-generated scientific responses |
| Reasoning Evaluator | Assessment of scientific reasoning |
| Integrated Evaluator | Combines code and reasoning evaluation where linked |
| Benchmark Analytics | Aggregation and comparison of evaluation results |
| Ollama Provider | Local AI model communication |
| Docker Sandbox | Isolated execution of generated Python code |
| Scientific Validator | Validates generated code against trusted scientific test cases |
| Execution Reporting | Structured execution results and error classification |
| Dashboard | Presents evaluation results and visualizations |

## 3. Design Principles

- Modular architecture with clearly separated responsibilities.
- Reproducible scientific evaluation.
- Provider-independent AI evaluation.
- Controlled execution of AI-generated code.
- Structured reporting and measurable results.
- Automated testing and static code analysis.
