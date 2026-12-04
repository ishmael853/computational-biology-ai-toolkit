# Computational Biology & AI Evaluation Toolkit

A Python-based scientific computing and AI evaluation project combining computational biology, statistical analysis, automated testing, and scientific reasoning assessment.

The toolkit demonstrates how biological sequence analysis and structured evaluation benchmarks can be used to assess scientific code correctness, input robustness, and reasoning quality.

## Project Overview

This project integrates computational biology workflows with an AI scientific evaluation framework.

It focuses on four areas:

- Biological sequence analysis and processing.
- Statistical analysis and scientific visualization.
- Automated evaluation of scientific code.
- Assessment of scientific reasoning and response quality.

## Key Features

### 1. DNA Sequence Analysis
- DNA nucleotide composition analysis.
- GC-content calculation.
- IUPAC nucleotide ambiguity support.
- FASTA file processing using Biopython.
- Input validation and error handling.

### 2. Scientific Data Processing
- Pandas-based sequence processing.
- Statistical summaries.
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
- Difficulty-level and category performance charts.

### 5. AI Scientific Code Evaluation
- Structured DNA evaluation dataset.
- Trusted reference implementation.
- Automated candidate evaluation.
- Input normalization and validation tests.
- IUPAC ambiguity evaluation.
- Accuracy and reliability metrics.
- Difficulty-level and category-level analysis.

### 6. Scientific Reasoning Evaluation
- Scientific correctness assessment.
- Reasoning quality assessment.
- Explanation completeness.
- Reproducibility assessment.
- Scientific error classification.
- Weighted quality scoring.

### 7. Integrated Evaluation Dashboard
- Code benchmark performance.
- Scientific reasoning scores.
- Error distribution.
- Evaluation coverage.
- Machine-readable JSON reports.

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core implementation |
| Biopython | Biological sequence processing |
| NumPy | Numerical computation |
| Pandas | Scientific data processing |
| SciPy | Statistical analysis |
| Matplotlib | Scientific visualization |
| Pytest | Automated testing |
| JSON | Evaluation datasets and reports |
| Git and GitHub | Version control |

## Project Structure

```text
computational-biology-ai-toolkit/
│
├── data/
│   ├── sample_sequences.fasta
│   ├── evaluation_dataset.json
│   └── reasoning_evaluation_dataset.json
│
├── outputs/
│   ├── benchmark_analytics.json
│   ├── evaluation_report.json
│   ├── integrated_evaluation_report.json
│   ├── reasoning_evaluation_report.json
│   ├── scientific_experiment_report.json
│   ├── dashboard_report.json
│   └── evaluation_dashboard.png
│
├── src/
│   └── bio_toolkit/
│       ├── sequence_analyzer.py
│       ├── data_processor.py
│       ├── statistics.py
│       ├── visualization.py
│       ├── reporting.py
│       ├── benchmark_dataset.py
│       ├── reference.py
│       ├── evaluation.py
│       ├── benchmark_analytics.py
│       ├── reasoning_evaluator.py
│       ├── integrated_evaluator.py
│       └── dashboard.py
│
├── tests/
├── generate_visualizations.py
├── run_scientific_experiment.py
├── run_evaluation.py
├── run_benchmark_analytics.py
├── run_reasoning_evaluation.py
├── run_integrated_evaluation.py
├── run_dashboard.py
├── requirements.txt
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

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the Toolkit

Run the automated tests:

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

## Current Benchmark Results

The current DNA benchmark contains 15 hand-authored test cases covering:

- Typical DNA sequences.
- Lowercase input normalization.
- IUPAC ambiguity symbols.
- Invalid nucleotide input.
- Empty sequences.
- Edge cases.

### Code Evaluation Results

| Candidate implementation | Passed | Failed | Accuracy |
|---|---:|---:|---:|
| Trusted reference implementation | 15 | 0 | 100% |
| Simulated flawed AI candidate | 3 | 12 | 20% |
| Simulated IUPAC-capable candidate | 15 | 0 | 100% |

### Scientific Reasoning Results

Three illustrative reasoning assessments are currently included.

| Assessment | Score | Quality band |
|---|---:|---|
| RE001 | 96% | Excellent |
| RE002 | 39% | Poor |
| RE003 | 58% | Poor |

Average reasoning score: **64.33%**.

## Evaluation Dashboard

The dashboard consolidates code benchmarking, scientific reasoning assessments, error classification, and evaluation coverage.

![Scientific AI Evaluation Dashboard](outputs/evaluation_dashboard.png)

## Scientific Methodology and Limitations

- The DNA benchmark is a small, hand-authored dataset. It does not establish general AI model performance.
- Candidate implementations are locally simulated examples, not results from independently tested external AI models.
- Reasoning scores are illustrative rubric assessments and have not been independently validated by domain experts.
- Code correctness and reasoning assessments are reported separately unless explicit candidate-to-assessment mappings are supplied.
- IUPAC ambiguity GC estimates assume equal probability among the bases represented by each ambiguity symbol.
- Sample DNA sequences are synthetic and are not experimental biological observations.
- Statistical significance does not necessarily imply biological significance.

## Testing and Reproducibility

The project uses Pytest for automated testing and generates structured JSON reports for scientific experiments and evaluation runs.

Reports include relevant metadata, configuration details, and evaluation results to support reproducibility and inspection.

## Future Development

Potential extensions include:

- Evaluation of externally generated AI scientific code.
- Larger and more diverse biological benchmark datasets.
- Expert-reviewed scientific reasoning assessments.
- Additional biological sequence analysis workflows.
- Interactive benchmark exploration.
- Advanced scientific model evaluation metrics.

## Author

**Ishmael Mogwasi**

BSc Computer Science  
Kisii University

GitHub: [github.com/ishmael853](https://github.com/ishmael853)

LinkedIn: [linkedin.com/in/ishmael-mogwasi-96986a333](https://linkedin.com/in/ishmael-mogwasi-96986a333)

## License

This project is currently provided for educational, research, and portfolio demonstration purposes.


## Local AI Model Evaluation with Ollama

The toolkit supports evaluating real responses from locally hosted AI models through Ollama.

### Supported integration

- Provider: Ollama
- Default model: `qwen2.5:1.5b`
- API communication: HTTP using Python's standard library
- Response format: Structured JSON
- Benchmark dataset: 15 scientific DNA GC-content test cases
- Evaluation: Numerical correctness and error classification

### Setup

1. Install Ollama from https://ollama.com/.
2. Download the default model:

```powershell
ollama pull qwen2.5:1.5b
```

3. Confirm that Ollama is running:

```powershell
ollama list
```

### Run the external model benchmark

From the project root, execute:

```powershell
python -c "from pathlib import Path; from src.bio_toolkit.ollama_benchmark_runner import run_ollama_benchmark; report = run_ollama_benchmark(output_path=Path('outputs/ollama_evaluation_report_v2.json')); print(report['summary'])"
```

The benchmark sends all 15 test cases to the local model, collects its structured responses, evaluates them against the reference dataset, and saves a JSON report.

### Experimental results

Real evaluation using `qwen2.5:1.5b` on December 4, 2026:

| Prompt version | Passed | Failed | Accuracy |
|---|---:|---:|---:|
| v1 | 2 | 13 | 13.33% |
| v2 | 1 | 14 | 6.67% |

Both experiments received responses for all 15 test cases.

### Experimental observations

The model demonstrated limitations in:

- Numerical GC-content calculations.
- IUPAC nucleotide ambiguity handling.
- Invalid sequence detection and error classification.

Removing numerical examples from the prompt did not improve benchmark accuracy.

These results are retained as experimental evidence rather than manually corrected or altered.

### Evaluation limitations

- The benchmark uses a small, hand-authored dataset of 15 cases.
- Results represent one local model and should not be generalized to all AI models.
- Prompt versions are experimental configurations, not independent scientific replications.
- The evaluator assesses reported answers and error classifications; it does not execute model-generated code.
- IUPAC ambiguity calculations use the project's documented equal-probability assumptions.
