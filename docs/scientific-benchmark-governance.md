# Scientific Benchmark Governance

## 1. Purpose

This document defines the provenance, scientific assumptions, integrity controls, review status, and maintenance procedures for the computational biology and scientific reasoning evaluation datasets.

The objectives are to:

- Preserve dataset provenance and version information.
- Detect accidental or unauthorized dataset changes using SHA-256 checksums.
- Independently validate DNA benchmark expected values.
- Distinguish illustrative reasoning assessments from independently verified scientific ground truth.
- Maintain consistency between source datasets and their packaged copies.

## 2. Dataset inventory

The project currently maintains two evaluation datasets.

| Dataset | File | Version | Review status |
|---|---|---|---|
| DNA GC Content | `evaluation_dataset.json` | 3.0 | Pending independent review |
| Scientific Reasoning | `reasoning_evaluation_dataset.json` | 1.0 | Not independently reviewed |

The canonical source files are maintained in the repository's `data/` directory.

Packaged copies are maintained in `src/bio_toolkit/data/` and included in Python distributions.

The packaged copies must remain byte-for-byte identical to their canonical source files.

## 3. Manifest and provenance

The manifest is maintained in:

- `data/benchmark_manifest.json`
- `src/bio_toolkit/data/benchmark_manifest.json`

Both copies must remain identical.

Each dataset record contains:

- Dataset filename and version.
- SHA-256 checksum.
- Dataset creator.
- Source references.
- Methodological description.
- Review status.
- Reviewer information, where applicable.

The current maintainer is `ishmael853`.

The manifest records the current review status honestly. A pending review or a status of `not_independently_reviewed` must not be represented as independent scientific approval.

The manifest does not contain its own checksum. Its integrity is instead supported by source control and consistency checks.

## 4. DNA GC content benchmark

### 4.1 Scientific convention

The DNA benchmark evaluates expected GC content.

For an unambiguous DNA sequence:

\[
GC(\%) = \frac{G+C}{A+C+G+T}\times 100
\]

For IUPAC ambiguity symbols, the benchmark assumes equal probability among the nucleotides represented by each symbol.

For example:

- `R` represents A or G, giving an expected GC contribution of 50%.
- `Y` represents C or T, giving an expected GC contribution of 50%.
- `S` represents G or C, giving an expected GC contribution of 100%.
- `W` represents A or T, giving an expected GC contribution of 0%.
- `N` represents any of A, C, G, or T, giving an expected GC contribution of 50%.

This is an explicit mathematical assumption for the benchmark. It does not establish the actual nucleotide frequencies of an unknown biological sample.

### 4.2 Independent validation

The independent implementation is maintained in:

`src/bio_toolkit/benchmark_integrity.py`

It uses a separately defined IUPAC nucleotide mapping rather than importing the production reference implementation's GC mapping.

The validator checks:

- Dataset structure and sequence types.
- Valid nucleotide symbols.
- Expected GC percentages.
- Expected exception cases.
- Numeric agreement within an absolute tolerance of `1e-9`.

The validator raises an error when an expected value or exception declaration is inconsistent with the independent calculation.

The independent validation is a computational cross-check. It is not a substitute for independent domain-expert review of the benchmark's scientific assumptions.

### 4.3 Empirical AI model evaluation

A controlled experiment was conducted to assess the repeatability and scientific accuracy of the DNA GC content benchmark when evaluated using a local Ollama model.

**Experimental configuration**

| Parameter | Value |
|---|---|
| Model | `qwen2.5:3b` |
| Dataset version | 3.0 |
| Prompt version | `gc-content-v2` |
| Temperature | 0.0 |
| Seed | 42 |
| Test cases | 15 |
| Executions | 2 |

**Results**

| Metric | Execution 1 | Execution 2 |
|---|---:|---:|
| Passed cases | 2/15 | 2/15 |
| Accuracy | 13.33% | 13.33% |
| Successful generations | 15/15 | 15/15 |
| Provider errors | 0 | 0 |

All 15 raw model responses were identical between the two executions.

**Interpretation**

The experiment demonstrates repeatable outputs under the tested local environment and configuration. However, repeatability must not be confused with scientific correctness. An accuracy of 13.33% is insufficient for reliable scientific evaluation.

The observed failures included incorrect numerical calculations and failure to reject invalid DNA sequences. Because all generations completed without provider errors, the failures were attributable to model response quality and task adherence rather than provider availability.

The results do not establish reproducibility across different hardware, Ollama versions, model revisions, or execution environments.

**Governance decisions**

- Retain dataset version 3.0 and its independently validated expected values.
- Do not weaken scientific correctness checks or increase evaluation tolerance to accommodate model errors.
- Preserve raw model responses and execution metadata for subsequent analysis.
- Treat this model configuration as experimentally reproducible but scientifically unreliable for this benchmark.
- Require further controlled experiments before considering any model suitable for scientific use.

The experiment reports are retained as supporting evidence:

- `benchmark-report-qwen2.5-3b-v2-seeded.json`
- `benchmark-report-qwen2.5-3b-v2-seeded-repeat.json`

## 5. Scientific reasoning benchmark

The scientific reasoning dataset contains illustrative assessments of model responses.

Its rubric evaluates four dimensions:

| Dimension | Weight |
|---|---:|
| Scientific correctness | 40% |
| Reasoning quality | 25% |
| Completeness | 20% |
| Reproducibility | 15% |

Each dimension is scored on a scale from 0 to 5.

The weighted score is calculated using the normalized rubric weights.

The dataset includes examples involving:

- Correct interpretation of GC content.
- Incorrect GC calculations.
- Incomplete experimental methodology.

These examples demonstrate the project's assessment methodology. Their scores are not experimentally established ground truth, and the assessments have not been independently reviewed.

Evaluation reports must preserve this limitation and must not describe the illustrative assessments as independently verified scientific facts.

## 6. Integrity verification

The integrity module provides SHA-256 calculation and verification functions.

The manifest records the expected checksum for each dataset.

The following checks should pass before a release:

1. Both source datasets match their manifest checksums.
2. Both packaged datasets match their manifest checksums.
3. Source and packaged dataset copies are identical.
4. Both manifest copies are identical.
5. Independent DNA scientific validation succeeds.
6. Automated tests pass.

A checksum match establishes byte-level consistency with the recorded manifest value. It does not independently establish scientific correctness or authorship.

## 7. Dataset change management

Any dataset modification must follow this procedure:

1. Update the canonical dataset in `data/`.
2. Review the scientific and structural implications of the change.
3. Increment the dataset version when the change warrants a new version.
4. Copy the updated dataset into `src/bio_toolkit/data/`.
5. Recalculate its SHA-256 checksum.
6. Update the corresponding manifest record.
7. Copy the updated manifest into the packaged data directory.
8. Run integrity verification and independent scientific validation.
9. Run the complete automated test suite.
10. Review the changes before committing them.

Never update a checksum merely to make an integrity check pass without first investigating the underlying dataset change.

## 8. Review and approval policy

The current review declarations are:

- DNA GC Content: pending independent review.
- Scientific Reasoning: not independently reviewed.

A future independent review should record the reviewer's identity and the review outcome in the manifest.

Only update a dataset's review status to `independently_reviewed` after a genuine independent review has occurred.

The project maintainer and dataset creator are not automatically considered independent reviewers.

## 9. Automated verification

The project uses automated tests to verify checksum handling, manifest validation, provenance requirements, independent DNA calculations, and detection of inconsistent benchmark expectations.

Continuous integration should also verify that the scientific datasets and manifest are included in the built Python distribution.

These controls reduce the risk of accidental dataset corruption and inconsistent packaging. They do not guarantee that every benchmark is scientifically complete or free of bias.

## 10. Limitations

The current governance controls have important limitations:

- The DNA benchmark's assumptions still require independent scientific review.
- The reasoning assessments are illustrative and have not been independently reviewed.
- A checksum cannot prove that a dataset is scientifically correct.
- A successful automated test suite cannot replace expert review.
- The recorded provenance is project-maintained metadata, not external certification.

These limitations must remain visible in project documentation and relevant evaluation reports.
