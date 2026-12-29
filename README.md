# Computational Biology & AI Evaluation Toolkit

[![CI](https://github.com/ishmael853/computational-biology-ai-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/ishmael853/computational-biology-ai-toolkit/actions/workflows/ci.yml)
![Python 3.14](https://img.shields.io/badge/Python-3.14-blue)
![License](https://img.shields.io/badge/License-MIT-green)

A Python-based computational biology and scientific AI evaluation platform for validating scientific computations, benchmarking AI-generated answers, comparing model performance, and assessing provider reliability.

The toolkit combines deterministic scientific evaluation, structured benchmark reporting, AI provider integration, repeatability analysis, isolated code execution, persistent experiment tracking, and a browser-based interface backed by a REST API.

---

## Table of Contents

- [Overview](#overview)
- [Core Capabilities](#core-capabilities)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Environment Configuration](#environment-configuration)
- [K-mer Analysis](#k-mer-analysis)
- [Transcriptomics Analysis](#transcriptomics-analysis)
- [Protein Secondary Structure Analysis](#protein-secondary-structure-analysis)
- [RNA Secondary Structure Analysis](#rna-secondary-structure-analysis)
- [Open Reading Frame Analysis](#open-reading-frame-analysis)
- [Primer Design](#primer-design)
- [Web Interface and REST API](#web-interface-and-rest-api)
- [Database and Experiment Persistence](#database-and-experiment-persistence)
- [Background Worker](#background-worker)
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
- [Limitations](#limitations)
- [License](#license)
- [Author](#author)

---

## Overview

The Computational Biology & AI Evaluation Toolkit is designed to evaluate the reliability of scientific computations and AI-assisted scientific reasoning.

It provides a reproducible evaluation environment where reference implementations, candidate algorithms, and AI-generated responses can be assessed against structured scientific datasets.

The project currently focuses on DNA GC-content calculation and scientific reasoning evaluation.

Its architecture separates scientific evaluation from AI provider integration, allowing the evaluation workflow to remain independent of a particular model backend.

The platform also provides persistent experiment management through a database-backed API and a browser-based interface.

### Project Objectives

- Validate computational biology algorithms against reference results.
- Evaluate AI-generated scientific answers using structured datasets.
- Compare the performance of different AI models.
- Measure consistency across repeated benchmark executions.
- Track execution metadata and provider errors.
- Check provider connectivity and model availability before benchmarking.
- Execute generated Python code in a restricted environment.
- Manage experiments and benchmark runs through a REST API.
- Persist experiment configurations, execution metadata, and results.
- Provide role-based access control for API resources.
- Produce structured reports suitable for inspection and reproducibility.

---

## Core Capabilities

| Capability | Description |
|---|---|
| Scientific validation | Tests candidate scientific algorithms against reference results |
| DNA GC-content evaluation | Evaluates DNA sequences, including supported IUPAC ambiguity symbols |
| K-mer analysis | Counts overlapping nucleotide k-mers, analyzes multiple k values, and compares k-mer profiles |
| Transcriptomics analysis | Loads gene-level RNA-seq count matrices, calculates TPM and FPKM, summarizes expression, and calculates descriptive log2 fold changes |
| Protein secondary structure analysis | Analyzes supplied DSSP assignments and calculates helix, sheet, and coil composition |
| RNA secondary structure analysis | Validates RNA sequences and supplied dot-bracket structures, identifies stems and hairpin loops, and reports pairing statistics |
| Open reading frame analysis | Identifies complete ORFs across six reading frames, supports genetic-code selection, and analyzes FASTA sequences |
| Primer design | Designs compatible forward and reverse DNA primers, evaluates GC content and melting temperature, and reports amplicon and 3-prime complementarity metrics |
| AI benchmarking | Evaluates model-generated responses against expected scientific answers |
| Provider abstraction | Separates benchmark logic from provider-specific implementation |
| Model comparison | Compares multiple AI benchmark reports |
| Repeatability analysis | Evaluates consistency across repeated benchmark runs |
| Readiness diagnostics | Checks provider availability and requested model availability |
| Execution metadata | Records provider, model, timing, and execution information |
| Structured reporting | Produces machine-readable benchmark and evaluation results |
| Experiment persistence | Stores experiment configurations and execution records |
| REST API | Exposes authentication, experiment, run, and comparison operations |
| Role-based access control | Applies administrator, researcher, and viewer permissions |
| Browser interface | Provides an interface for managing and inspecting experiments |
| Background processing | Supports worker-based experiment run processing |
| Secure execution | Runs candidate Python code in a restricted Docker environment |
| Automated testing | Uses pytest, coverage, Ruff, and MyPy |

---

## Architecture

The toolkit uses a modular architecture with separate components for scientific evaluation, AI integration, execution, reporting, persistence, and application interfaces.

```text
                         Web Browser
                              |
                              v
                       FastAPI Application
                              |
              +---------------+----------------+
              |               |                |
              v               v                v
         Authentication   Experiment API    Health API
              |               |
              |               v
              |        Access Control
              |               |
              +---------------+
                              |
                              v
                      Persistence Layer
                              |
                              v
                         Database
                              |
              +---------------+----------------+
              |                                |
              v                                v
       Experiment Worker              CLI / Public API
              |                                |
              +---------------+----------------+
                              |
              +---------------+----------------+
              |               |                |
              v               v                v
      Scientific Evaluation  AI Benchmarking  Provider Diagnostics
              |               |                |
              v               v                v
       Reference Dataset  Provider Factory  Readiness Interface
              |               |                |
              v               v                v
       Validation        Model Responses    Service / Model Status
              |               |
              +---------------+
                      |
                      v
               Structured Reports
                      |
             +--------+---------+
             |                  |
             v                  v
       Model Comparison   Repeatability Analysis
```

### Architectural Principles

1. **Separation of concerns:** Scientific evaluation, AI integration, persistence, and execution are maintained as separate responsibilities.
2. **Provider abstraction:** Benchmark code uses a standardized provider interface.
3. **Reproducibility:** Dataset versions, model identities, execution metadata, and benchmark results are recorded.
4. **Validation:** Inputs, API requests, and benchmark reports are validated before processing.
5. **Security:** API resources are protected by authentication and role-based authorization. AI-generated code is executed in a restricted Docker environment.
6. **Persistence:** Experiments and execution records are stored using a database-backed repository layer.
7. **Testability:** External services are isolated from deterministic automated tests wherever possible.

---

## Project Structure

The following is a simplified view of the repository's main organization:

```text
computational-biology-ai-toolkit/
│
├── src/
│   └── bio_toolkit/
│       ├── api/
│       │   ├── app.py
│       │   ├── auth.py
│       │   ├── dependencies.py
│       │   ├── experiments.py
│       │   ├── schemas.py
│       │   └── users.py
│       │
│       ├── web/
│       │   ├── index.html
│       │   ├── app.css
│       │   └── app.js
│       │
│       ├── persistence/
│       │   ├── models.py
│       │   ├── repository.py
│       │   └── ...
│       │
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
│   ├── test_api.py
│   ├── test_api_experiments.py
│   ├── test_persistence_repository.py
│   ├── test_persistence_postgresql.py
│   ├── test_ai_benchmark_runner.py
│   ├── test_ai_model_comparison.py
│   ├── test_ai_benchmark_repeatability.py
│   ├── test_benchmark_integrity.py
│   ├── test_cli.py
│   └── ...
│
├── alembic/
│   └── versions/
│
├── data/
│   └── evaluation_dataset.json
│
├── docs/
│   └── ...
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── .env.example
├── .gitignore
├── Dockerfile
├── alembic.ini
├── pyproject.toml
├── README.md
└── ...
```

The structure above highlights the main architecture. Additional modules, migrations, tests, reports, and documentation are maintained in the repository.

---

## Requirements

- Python 3.14 or compatible supported interpreter
- pip
- Git
- Docker Desktop or Docker Engine for sandbox execution
- Ollama for local AI model benchmarking
- PostgreSQL for production database deployments

The scientific evaluation and deterministic automated tests do not require a running AI model.

The web interface and REST API require the API dependencies. The `api` extra includes the persistence dependencies required for database-backed experiment management. Install the separate `persistence` extra when database support is needed without the API.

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

Install the development and API dependencies:

```powershell
pip install -e ".[dev,api]"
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

### Example development configuration

```dotenv
APP_ENV=development

AI_PROVIDER=ollama

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:1.5b
OLLAMA_TIMEOUT=120

LOG_LEVEL=INFO
```

### API and database configuration

The API uses a JWT signing secret. Database-backed application deployments also require an appropriate database connection string.

Example configuration for a production-style PostgreSQL deployment:

```dotenv
APP_ENV=production

AI_PROVIDER=ollama

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:1.5b
OLLAMA_TIMEOUT=120

LOG_LEVEL=INFO

DATABASE_URL=postgresql+psycopg://username:password@localhost:5432/bio_toolkit

JWT_SECRET_KEY=replace-with-a-random-secret-at-least-32-bytes-long
```

Generate a suitable secret rather than using the example value:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Keep the generated secret private. Do not commit `.env` or production credentials to version control.

### Configuration Variables

| Variable | Purpose |
|---|---|
| `APP_ENV` | Application environment |
| `AI_PROVIDER` | Configured AI provider |
| `OLLAMA_BASE_URL` | Ollama service endpoint |
| `OLLAMA_MODEL` | Default model used for AI evaluation |
| `OLLAMA_TIMEOUT` | Request timeout |
| `LOG_LEVEL` | Application logging level |
| `MAFFT_ROOT` | Optional path to the extracted MAFFT distribution |
| `MAFFT_TIMEOUT` | Maximum MAFFT execution time in seconds (default: 120) |
| `MAFFT_MAX_OUTPUT_BYTES` | Maximum captured MAFFT alignment output size (default: 10485760) |
| `DATABASE_URL` | Database connection string |
| `JWT_SECRET_KEY` | Secret used to sign API access tokens |

The JWT signing secret must contain at least 32 bytes.

Use `.env.example` to document configuration without exposing local credentials or environment-specific values.

---

## Multiple-Sequence Alignment

The toolkit supports nucleotide multiple-sequence alignment (MSA) through
[MAFFT](https://mafft.cbrc.jp/alignment/software/). This is separate from
the toolkit's pairwise sequence alignment functionality.

MAFFT is an optional external dependency. To use MSA, download and extract
a compatible MAFFT distribution, then configure its installation directory
through `MAFFT_ROOT`.

Example development configuration:

```dotenv
MAFFT_ROOT=C:\tools\mafft-win
MAFFT_TIMEOUT=120
MAFFT_MAX_OUTPUT_BYTES=10485760
```

The MAFFT settings are:

- `MAFFT_ROOT`: Path to the extracted MAFFT distribution. The installation
  must contain `usr/bin/bash.exe`, `usr/bin/mafft`, and `usr/lib/mafft`.
- `MAFFT_TIMEOUT`: Maximum execution time in seconds. Defaults to 120.
- `MAFFT_MAX_OUTPUT_BYTES`: Maximum alignment output captured by the toolkit.
  Defaults to 10 MiB.

When MAFFT is not configured, the rest of the toolkit remains usable.
MSA operations require a valid MAFFT installation.

### Python usage

Use `align_multiple_sequences` to align nucleotide sequences supplied
directly in Python:

```python
from bio_toolkit.config import load_settings
from bio_toolkit.multiple_alignment_analyzer import align_multiple_sequences

settings = load_settings()

sequences = [
    ("reference", "ATGCCGTAGC"),
    ("sample_1", "ATGACCGTAGC"),
    ("sample_2", "ATGCCGTAGC"),
]

result = align_multiple_sequences(
    sequences,
    mafft_root=settings.mafft_root,
    timeout=settings.mafft_timeout,
    max_output_bytes=settings.mafft_max_output_bytes,
)

print(result["aligned_sequences"])
print(result["consensus_sequence"])
print(result["conserved_positions"])
print(result["variable_positions"])
print(result["gap_positions"])
```

For FASTA input files, use `align_fasta`:

```python
from bio_toolkit.config import load_settings
from bio_toolkit.multiple_alignment_analyzer import align_fasta

settings = load_settings()

result = align_fasta(
    "sequences.fasta",
    mafft_root=settings.mafft_root,
    timeout=settings.mafft_timeout,
    max_output_bytes=settings.mafft_max_output_bytes,
)
```

The analysis includes aligned and original sequences, an IUPAC consensus
sequence, conserved and variable positions, gap statistics, per-sequence
gap counts, and per-column residue statistics. Positions are 1-based.

---
## K-mer Analysis

The toolkit supports k-mer analysis for DNA sequences through
`bio_toolkit.kmer_analyzer`. K-mers are contiguous subsequences of a
specified length. Windows overlap by default, so every valid starting
position contributes to the count.

The implementation supports:

- Counting overlapping k-mers for a specified k.
- Analyzing multiple k values for the same sequence.
- Generating k-mer profiles from individual FASTA records.
- Reporting total, unique, and repeated k-mers.
- Reporting k-mer frequencies as percentages.
- Optional reverse-complement canonicalization, which treats a k-mer
  and its reverse complement as the same representation.
- Comparing profiles using Jaccard similarity over distinct k-mer sets.

Supported IUPAC DNA symbols are accepted and treated as literal symbols
when constructing k-mers. They are not expanded into all possible
nucleotide combinations.

### Python usage

Import the public functions directly from `bio_toolkit`:

```python
from bio_toolkit import (
    analyze_kmer_fasta,
    analyze_kmer_sizes,
    analyze_kmers,
    compare_kmer_profiles,
    count_kmers,
)

sequence = "ATATATGC"

# Count overlapping k-mers.
counts = count_kmers(sequence, k=3)
print(counts)

# Generate a detailed profile.
profile = analyze_kmers(
    sequence_id="sample_1",
    sequence=sequence,
    k=3,
)
print(profile["counts"])
print(profile["frequencies"])
print(profile["repeated"])

# Analyze multiple k values.
profiles = analyze_kmer_sizes(
    sequence_id="sample_1",
    sequence=sequence,
    k_values=[2, 3, 4],
)

# Analyze every record in a FASTA file.
fasta_profiles = analyze_kmer_fasta(
    "sequences.fasta",
    k=3,
)

# Compare two profiles.
comparison = compare_kmer_profiles(
    profiles[0],
    analyze_kmers(
        sequence_id="sample_2",
        sequence="ATATCGGC",
        k=2,
    ),
)
print(comparison["jaccard_similarity"])
```

The profile includes sequence metadata, k, canonicalization status,
total and unique k-mer counts, repeated k-mers, counts, and frequencies.
Jaccard similarity compares the distinct k-mer sets of two compatible
profiles.

Input validation rejects empty or invalid sequences, non-positive k
values, and k values longer than the sequence. Profile comparisons
require matching k values and canonicalization settings.

---

## Transcriptomics Analysis

The toolkit provides gene-level RNA-seq expression analysis through
`bio_toolkit.transcriptomics_analyzer`. Rows represent genes and columns
represent samples.

Supported functionality includes:

- Loading gene-level RNA-seq count matrices from CSV, TSV, or TXT files.
- Validating gene identifiers, sample names, and raw count values.
- Calculating Transcripts Per Million (TPM).
- Calculating Fragments Per Kilobase of transcript per Million mapped reads (FPKM).
- Summarizing gene expression across samples.
- Calculating descriptive log2 fold changes between two sample groups.

### Input data

The expression matrix must contain a `gene_id` column by default, followed
by one column per sample. Sample values must be finite, nonnegative integer
raw counts. The loader infers the delimiter from the file extension; an
alternative single-character delimiter can be supplied explicitly.

TPM and FPKM calculations require gene lengths in base pairs. Gene lengths
must be positive, finite numeric values and must cover exactly the genes
in the expression matrix.

### Python usage

Import the public functions directly from `bio_toolkit`:

```python
import pandas as pd

from bio_toolkit import (
    analyze_gene_expression,
    calculate_fpkm,
    calculate_log2_fold_change,
    calculate_tpm,
    load_expression_matrix,
)

# Load a gene-level raw count matrix.
counts = load_expression_matrix("counts.csv")

# Supply gene lengths in base pairs, indexed by gene identifier.
gene_lengths = pd.Series(
    {
        "GENE1": 1500,
        "GENE2": 2200,
    },
    name="length_bp",
)

# Normalize the raw counts.
tpm = calculate_tpm(counts, gene_lengths)
fpkm = calculate_fpkm(counts, gene_lengths)

# Summarize expression across samples.
summary = analyze_gene_expression(tpm)

# Compare treated samples against control samples.
fold_changes = calculate_log2_fold_change(
    tpm,
    condition_a_samples=["control_1", "control_2"],
    condition_b_samples=["treated_1", "treated_2"],
)
```

The gene identifiers in the example gene-length mapping must match the
identifiers in the loaded count matrix. In a real analysis, provide the
complete gene-length mapping for the dataset.

### Interpreting log2 fold change

The log2 fold-change function compares the mean expression of condition B
against condition A:

`log2((mean_condition_b + pseudocount) / (mean_condition_a + pseudocount))`

The default pseudocount is `1.0`. A positive value indicates higher mean
expression in condition B, while a negative value indicates lower mean
expression in condition B.

This calculation is descriptive. It does not perform statistical
differential-expression testing and does not produce p-values or
adjusted p-values. TPM, FPKM, and descriptive fold changes should not
be interpreted as substitutes for a validated statistical RNA-seq
differential-expression method.

---

## Protein Secondary Structure Analysis

The protein secondary structure module analyzes externally supplied DSSP
assignments against protein sequences. It reports residue-level classifications
and the structural composition of each protein.

### DSSP assignment groups

| DSSP codes | Structural class |
|---|---|
| H, G, I | Helix |
| E, B | Beta sheet |
| T, S, C, `-`, space | Coil |

The module validates amino acid sequences, DSSP assignment characters, and
sequence-to-assignment length consistency. FASTA batch analysis requires an
assignment string for every FASTA record ID.

### Python usage

The following example demonstrates the public API. The FASTA file must
contain a record with the ID `protein_1`.

```python
from bio_toolkit import (
    analyze_protein_secondary_structure,
    analyze_protein_secondary_structure_fasta,
)

sequence = "MKTAYIAKQRQISFVK"
assignments = "HHHHEEECCCCCHHHH"

result = analyze_protein_secondary_structure(
    sequence_id="protein_1",
    sequence=sequence,
    assignments=assignments,
)

print(result["structure_counts"])
print(result["structure_percentages"])

batch_results = analyze_protein_secondary_structure_fasta(
    "proteins.fasta",
    {"protein_1": assignments},
)
```

This module analyzes supplied DSSP assignments; it does not predict
protein secondary structure or generate DSSP assignments.

## RNA Secondary Structure Analysis

Analyzes RNA secondary structures provided in dot-bracket notation. This module validates sequence and structure compatibility, identifies base pairs, and summarizes structural features. It does not predict RNA folding.

Available package-level functions:

- `parse_dot_bracket(structure)` — parses dot-bracket notation into base-pair coordinates.
- `validate_rna_structure(sequence, structure)` — validates the sequence, structure, and compatible base pairing.
- `analyze_rna_stems(structure)` — identifies contiguous stems and terminal hairpin loops.
- `analyze_rna_secondary_structure(sequence_id, sequence, structure)` — produces an integrated report with paired and unpaired percentages, canonical and wobble pair counts, stems, and hairpin-loop statistics.

## Open Reading Frame Analysis

The ORF analysis module identifies complete protein-coding open reading frames in DNA sequences. It scans all three forward reading frames and all three reverse-complement reading frames.

Features include:

- Six-frame ORF detection across both DNA strands.
- Support for NCBI genetic code tables by numeric identifier or supported table name.
- Configurable minimum ORF length in amino-acid residues, excluding the terminal stop codon.
- Retention of nested ORFs.
- Translation of ambiguous codons as `X`.
- FASTA batch analysis.
- Zero-based, half-open nucleotide coordinates relative to the original input sequence.

The reported nucleotide sequence includes the terminal stop codon, while the translated protein sequence excludes it. Only complete ORFs with a recognized start codon and an in-frame stop codon are reported.

### Python usage

```python
from bio_toolkit import find_open_reading_frames, analyze_orfs, analyze_orfs_fasta

sequence = "ATGGCTTAA"
orfs = find_open_reading_frames(sequence, min_orf_length=1, table=1)
result = analyze_orfs(
    sequence_id="coding_sequence_1", sequence=sequence, min_orf_length=1, table=1
)
batch_results = analyze_orfs_fasta("sequences.fasta", min_orf_length=10, table=1)
```

The analysis reports sequence identifiers, strand, reading frame, start and end coordinates, start and stop codons, nucleotide and protein sequences, and ORF lengths.

### REST API

Authenticated endpoint:

```text
POST /api/v1/orfs/analyze
```

Submit a multipart form containing:

- `file` — FASTA file.
- `min_orf_length` — minimum protein length in amino-acid residues (default: `1`).
- `table` — NCBI genetic code table identifier or supported name (default: `1`).

The endpoint is restricted to administrator and researcher roles. It validates uploaded FASTA records and returns the ORF analysis for each sequence.

## Primer Design

The primer design module identifies candidate forward and reverse DNA primer pairs for a supplied DNA template.

Features include:

- Configurable minimum and maximum primer lengths.
- GC-content and melting-temperature constraints.
- Configurable amplicon size limits.
- Forward and reverse primer pair compatibility assessment.
- Evaluation of melting-temperature differences and 3-prime complementarity.
- Ranking of candidate pairs by compatibility-related metrics.
- Configurable maximum number of returned primer pairs.

The analysis accepts unambiguous DNA sequences containing A, T, G, and C. It returns primer sequences, their positions, GC content, melting temperatures, amplicon size, and compatibility metrics.

### Python usage

```python
from bio_toolkit import design_primers

template = "ATGCGTACGTAGCTAGCT" + "A" * 100 + "TGATCGTACTCGAATCGT"

primer_pairs = design_primers(
    template=template,
    min_length=18,
    max_length=25,
    min_gc=40.0,
    max_gc=60.0,
    min_tm=50.0,
    max_tm=65.0,
    min_amplicon_size=100,
    max_amplicon_size=1000,
    max_results=10,
)
```

The function returns candidate primer pairs ranked by melting-temperature difference, 3-prime complementarity, and amplicon size. An empty list indicates that no candidates satisfied the configured constraints.

### REST API

Authenticated endpoint:

```text
POST /api/v1/primers/design
```

Submit a JSON request containing:

- `template` — DNA template sequence (required; maximum 10,000 bases).
- `min_length` — minimum primer length (default: `18`).
- `max_length` — maximum primer length (default: `25`).
- `min_gc` — minimum GC percentage (default: `40.0`).
- `max_gc` — maximum GC percentage (default: `60.0`).
- `min_tm` — minimum melting temperature (default: `50.0`).
- `max_tm` — maximum melting temperature (default: `65.0`).
- `min_amplicon_size` — minimum amplicon size (default: `100`).
- `max_amplicon_size` — maximum amplicon size (default: `1000`).
- `max_results` — maximum number of candidate pairs (default: `10`).

The endpoint is restricted to administrator and researcher roles. It returns the template length, number of candidate pairs, and detailed metrics for each returned pair. Invalid sequences and parameter combinations produce validation errors.

## Web Interface and REST API

The toolkit includes a browser-based interface served directly by the FastAPI application.

The interface provides access to experiment management and scientific evaluation workflows without requiring a separate frontend development server.

### Start the application

With the project and API dependencies installed and the environment configured, start the application using:

```powershell
uvicorn bio_toolkit.api.app:app --host 127.0.0.1 --port 8000
```

Open the following addresses:

| Resource | URL |
|---|---|
| Web interface | http://127.0.0.1:8000/ |
| Interactive API documentation | http://127.0.0.1:8000/docs |
| API health check | http://127.0.0.1:8000/api/v1/health |

The web interface is served by the application and its static assets are packaged with the Python distribution.

### Web interface capabilities

The browser interface supports:

- User authentication.
- Viewing the authenticated user's account information.
- Listing accessible experiments.
- Creating experiments.
- Inspecting experiment details.
- Editing experiment information and configuration.
- Viewing experiment runs.
- Monitoring run status.
- Cancelling eligible runs.
- Inspecting scientific benchmark results.
- Comparing completed experiment results.

Access to experiments and operations is governed by the API's authentication and authorization rules.

### REST API

The API is versioned under:

```text
/api/v1/
```

Principal endpoints include:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Application health check |
| `POST` | `/api/v1/auth/token` | Authenticate and obtain an access token |
| `GET` | `/api/v1/auth/me` | Retrieve the authenticated user's information |
| `GET` | `/api/v1/experiments` | List accessible experiments |
| `POST` | `/api/v1/experiments` | Create an experiment |
| `GET` | `/api/v1/experiments/{experiment_id}` | Retrieve an experiment |
| `PATCH` | `/api/v1/experiments/{experiment_id}` | Update an experiment |
| `POST` | `/api/v1/experiments/{experiment_id}/runs` | Create an experiment run |
| `GET` | `/api/v1/experiments/{experiment_id}/runs` | List experiment runs |
| `GET` | `/api/v1/experiments/{experiment_id}/comparison` | Compare completed experiment runs |
| `POST` | `/api/v1/orfs/analyze` | Analyze FASTA sequences for open reading frames |
| `POST` | `/api/v1/primers/design` | Design compatible DNA primer pairs |

See the interactive API documentation at `/docs` for request schemas, response formats, and available operations.

### Authentication

The API uses JSON Web Tokens (JWT) for authentication.

Obtain an access token through:

```text
POST /api/v1/auth/token
```

The authentication endpoint accepts user credentials and returns an access token when authentication succeeds.

Protected endpoints require the token in the HTTP authorization header:

```text
Authorization: Bearer <access-token>
```

The default access-token lifetime is 15 minutes.

### User roles and permissions

The API defines three application roles:

| Role | General permissions |
|---|---|
| `admin` | Administrative access and access to all experiments |
| `researcher` | Create and manage permitted experiments and runs |
| `viewer` | Read-only access to permitted resources |

Researchers are scoped to experiments they own. Administrators have broader access, including legacy experiments without an assigned owner.

Authorization is enforced by the API. Client-side interface restrictions do not replace server-side access checks.

### Create an administrator account

The project provides a command-line utility for creating an administrator:

```powershell
bio-benchmark-create-admin
```

The command prompts for the administrator's email address and password, then requests password confirmation.

Use a unique email address. The command does not create a duplicate account when the email is already registered.

---

## Database and Experiment Persistence

The toolkit includes a persistence layer for storing experiments and their execution records.

The persistence architecture uses SQLAlchemy and Alembic for database access, ORM models, and schema migrations.

### Supported database configuration

| Environment | Database |
|---|---|
| Development and testing | SQLite |
| Production | PostgreSQL |

The default development database is:

```text
sqlite:///./bio_toolkit.db
```

Production deployments should use an explicitly configured PostgreSQL connection string.

Example:

```text
postgresql+psycopg://username:password@localhost:5432/bio_toolkit
```

### Database migrations

Apply available migrations:

```powershell
alembic upgrade head
```

Check whether model definitions and migration state are synchronized:

```powershell
alembic check
```

Database migrations should be applied before starting a deployment that uses a newly updated schema.

### Persistent experiment records

Experiment records contain information such as:

- Experiment identity.
- Experiment name and description.
- Configuration.
- Ownership information.
- Creation and update metadata.

Experiment run records track execution information, including:

- Run identity.
- Associated experiment.
- Execution status.
- Execution metadata.
- Benchmark report data.
- Failure or recovery information.

Run statuses include:

- `pending`
- `running`
- `completed`
- `failed`
- `cancelled`

Completed reports are protected against modification through the persistence layer.

### Ownership and access control

Experiments can be associated with user accounts.

The API assigns ownership based on the authenticated user rather than trusting a client-supplied owner identifier.

Repository-level and API-level access controls help ensure that users can access only the resources permitted by their roles.

### Database operational considerations

- Back up production databases regularly.
- Apply migrations as part of controlled deployment procedures.
- Restrict database credentials to the application and authorized operators.
- Use PostgreSQL for production deployments.
- Keep database connection strings and passwords out of source control.

---

## Background Worker

The toolkit includes a command-line worker for processing experiment runs outside the web request lifecycle.

Start the worker using:

```powershell
bio-benchmark worker
```

Inspect worker options:

```powershell
bio-benchmark worker --help
```

For a single processing cycle:

```powershell
bio-benchmark worker --once
```

The worker processes eligible experiment runs using the persistence layer and records their execution outcomes.

Running the API and worker as separate processes allows the web application to handle client requests while background execution is handled independently.

For deployments that require continuous processing, run the worker as a separate managed process and configure appropriate process supervision and logging.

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

### Inspect available commands

```powershell
bio-benchmark --help
```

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

### Inspect experiments

```powershell
bio-benchmark experiments
```

The experiments command supports pagination and JSON output:

```powershell
bio-benchmark experiments --limit 10 --offset 0
bio-benchmark experiments --json
```

### Inspect experiment runs

```powershell
bio-benchmark runs --experiment-id <experiment-id>
```

### Compare experiment results

```powershell
bio-benchmark compare --experiment-id <experiment-id>
```

The comparison command can also write a report to a specified path:

```powershell
bio-benchmark compare --experiment-id <experiment-id> --output comparison-report.json
```

### Run the background worker

```powershell
bio-benchmark worker
```

Process one worker cycle:

```powershell
bio-benchmark worker --once
```

Inspect worker options:

```powershell
bio-benchmark worker --help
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

The project uses automated tests to verify scientific evaluation, provider integration, persistence, API behavior, reporting, and command-line operations.

### Run the test suite

```powershell
python -m pytest
```

### Run tests with coverage

```powershell
python -m pytest --cov=bio_toolkit --cov-report=term-missing
```

### Run API tests

```powershell
python -m pytest tests/test_api.py tests/test_api_experiments.py -q
```

### Run persistence tests

```powershell
python -m pytest tests/test_persistence_repository.py -q
```

### Run PostgreSQL integration tests

Configure `TEST_POSTGRESQL_URL` with a dedicated test database before running:

```powershell
python -m pytest tests/test_persistence_postgresql.py -q
```

Use a separate test database. Do not point integration tests at a production database.

### Run focused readiness tests

```powershell
python -m pytest tests/test_ollama_readiness.py -q
```

### Run provider tests

```powershell
python -m pytest tests/test_provider_factory.py tests/test_ollama_adapter.py -q
```

### Run CLI tests

```powershell
python -m pytest tests/test_cli.py -q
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
mypy src
```

### Check migration consistency

```powershell
alembic check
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
- PostgreSQL-backed integration testing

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
- Expanded operational monitoring for background workers.

Provider readiness diagnostics, AI model comparison, repeated benchmark analysis, persistent experiment management, the REST API, and the browser interface are implemented capabilities and are not listed as outstanding roadmap items.

---

## Limitations

- Current scientific evaluation coverage is focused on the datasets included in the repository.
- AI benchmark results depend on the configured provider, model, prompts, and execution environment.
- Provider readiness confirms connectivity and model availability, not scientific correctness.
- Local AI benchmarking requires the configured provider service to be running.
- Docker is required for isolated candidate-code execution.
- Sandbox configuration does not by itself establish that every deployment environment has been independently security-audited.
- Background execution requires a running worker process.
- Production deployments require appropriate database operations, secret management, backups, and process supervision.
- Benchmark results should be interpreted in the context of dataset coverage and repeated observations.

---

## License

This project is distributed under the MIT License.

---

## Author

**Ishmael Mogwasi**

GitHub: [github.com/ishmael853](https://github.com/ishmael853)

Project repository: [computational-biology-ai-toolkit](https://github.com/ishmael853/computational-biology-ai-toolkit)
