"""Input validation and loading for RNA-seq gene expression matrices."""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping
from pathlib import Path

import pandas as pd


def _validate_expression_matrix(
    expression_matrix: pd.DataFrame,
    *,
    require_integer_counts: bool = False,
) -> pd.DataFrame:
    """Validate a gene-by-sample expression matrix."""
    if not isinstance(expression_matrix, pd.DataFrame):
        raise TypeError("expression_matrix must be a pandas DataFrame.")

    if expression_matrix.empty:
        raise ValueError("Expression matrix must not be empty.")

    if expression_matrix.index.hasnans:
        raise ValueError("Gene identifiers must not contain missing values.")

    if not expression_matrix.index.is_unique:
        raise ValueError("Gene identifiers must be unique.")

    if any(
        not isinstance(gene_id, str) or not gene_id.strip()
        for gene_id in expression_matrix.index
    ):
        raise ValueError("Gene identifiers must be non-empty strings.")

    if len(expression_matrix.columns) == 0:
        raise ValueError("Expression matrix must contain at least one sample.")

    if not expression_matrix.columns.is_unique:
        raise ValueError("Sample identifiers must be unique.")

    if any(
        not isinstance(sample, str) or not sample.strip()
        for sample in expression_matrix.columns
    ):
        raise ValueError("Sample identifiers must be non-empty strings.")

    try:
        numeric_matrix = expression_matrix.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Expression values must be numeric.") from exc

    if numeric_matrix.isna().any().any():
        raise ValueError("Expression values must not contain missing values.")

    if (
        not numeric_matrix.map(
            lambda value: pd.notna(value) and abs(value) != float("inf")
        )
        .all()
        .all()
    ):
        raise ValueError("Expression values must be finite.")

    if (numeric_matrix < 0).any().any():
        raise ValueError("Expression values must not be negative.")

    if require_integer_counts:
        if (numeric_matrix % 1 != 0).any().any():
            raise ValueError("Raw read counts must be non-negative integers.")

        numeric_matrix = numeric_matrix.astype("int64")

    return numeric_matrix


def load_expression_matrix(
    file_path: str | Path,
    gene_id_column: str = "gene_id",
    delimiter: str | None = None,
) -> pd.DataFrame:
    """Load a gene-by-sample raw count matrix from CSV or TSV."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Expression matrix file not found: {path}")

    if not path.is_file():
        raise ValueError(f"Expression matrix path is not a file: {path}")

    if not isinstance(gene_id_column, str) or not gene_id_column.strip():
        raise ValueError("gene_id_column must be a non-empty string.")

    if delimiter is None:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            delimiter = ","
        elif suffix in {".tsv", ".txt"}:
            delimiter = "\t"
        else:
            raise ValueError(
                "Cannot infer delimiter. Use a .csv, .tsv, or .txt file, "
                "or provide delimiter explicitly."
            )

    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character.")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        try:
            header = next(csv.reader(file, delimiter=delimiter))
        except StopIteration as exc:
            raise ValueError("Expression matrix file is empty.") from exc

    if len(header) != len(set(header)):
        raise ValueError("Column names must be unique.")

    if any(not column.strip() for column in header):
        raise ValueError("Column names must be non-empty.")

    if gene_id_column not in header:
        raise ValueError(f"Gene identifier column '{gene_id_column}' was not found.")

    if len(header) < 2:
        raise ValueError("Expression matrix must contain at least one sample.")

    try:
        frame = pd.read_csv(
            path,
            sep=delimiter,
            encoding="utf-8-sig",
            dtype={gene_id_column: "string"},
        )
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Expression matrix file is empty.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError("Expression matrix file has an invalid structure.") from exc

    gene_ids = frame.pop(gene_id_column)

    if gene_ids.isna().any() or gene_ids.str.strip().eq("").any():
        raise ValueError("Gene identifiers must not be missing or empty.")

    if gene_ids.duplicated().any():
        raise ValueError("Gene identifiers must be unique.")

    frame.index = pd.Index(gene_ids.astype(str), name=gene_id_column)

    return _validate_expression_matrix(frame, require_integer_counts=True)


def _validate_gene_lengths(
    gene_ids: pd.Index,
    gene_lengths: Mapping[str, float] | pd.Series,
) -> pd.Series:
    """Validate and align gene lengths in base pairs to matrix gene IDs."""
    if isinstance(gene_lengths, pd.Series):
        if not gene_lengths.index.is_unique:
            raise ValueError("Gene-length identifiers must be unique.")
        lengths = gene_lengths.copy()
    elif isinstance(gene_lengths, Mapping):
        lengths = pd.Series(dict(gene_lengths))
    else:
        raise TypeError("gene_lengths must be a mapping or pandas Series.")

    if lengths.index.hasnans:
        raise ValueError("Gene-length identifiers must not be missing.")

    if any(
        not isinstance(gene_id, str) or not gene_id.strip() for gene_id in lengths.index
    ):
        raise ValueError("Gene-length identifiers must be non-empty strings.")

    missing = gene_ids.difference(lengths.index)
    extra = lengths.index.difference(gene_ids)

    if not missing.empty:
        raise ValueError(
            f"Gene lengths are missing for: {', '.join(map(str, missing))}."
        )

    if not extra.empty:
        raise ValueError(
            f"Gene lengths contain unknown identifiers: {', '.join(map(str, extra))}."
        )

    try:
        numeric_lengths = pd.to_numeric(lengths, errors="raise")
        lengths = pd.Series(
            numeric_lengths.to_numpy(dtype="float64"),
            index=lengths.index,
            name=lengths.name,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Gene lengths must be numeric.") from exc

    if lengths.isna().any():
        raise ValueError("Gene lengths must not contain missing values.")

    if not lengths.map(lambda value: abs(value) != float("inf")).all():
        raise ValueError("Gene lengths must be finite.")

    if (lengths <= 0).any():
        raise ValueError("Gene lengths must be greater than zero.")

    return lengths.reindex(gene_ids)


def calculate_tpm(
    counts: pd.DataFrame,
    gene_lengths: Mapping[str, float] | pd.Series,
) -> pd.DataFrame:
    """Calculate Transcripts Per Million (TPM) from raw read counts.

    Gene lengths must be supplied in base pairs. Each non-zero sample is
    normalized so that its TPM values sum to one million.
    """
    validated_counts = _validate_expression_matrix(
        counts,
        require_integer_counts=True,
    )
    lengths = _validate_gene_lengths(validated_counts.index, gene_lengths)

    counts_float = validated_counts.astype("float64")
    rates = counts_float.div(lengths / 1_000, axis="index")
    rate_totals = rates.sum(axis="index").replace(0, float("nan"))

    tpm = rates.div(rate_totals, axis="columns") * 1_000_000

    return tpm.fillna(0.0)


def calculate_fpkm(
    counts: pd.DataFrame,
    gene_lengths: Mapping[str, float] | pd.Series,
) -> pd.DataFrame:
    """Calculate Fragments Per Kilobase of transcript per Million mapped reads.

    Gene lengths must be supplied in base pairs. Zero-count libraries
    produce zero-valued columns.
    """
    validated_counts = _validate_expression_matrix(
        counts,
        require_integer_counts=True,
    )
    lengths = _validate_gene_lengths(validated_counts.index, gene_lengths)

    counts_float = validated_counts.astype("float64")
    library_sizes = counts_float.sum(axis="index").replace(0, float("nan"))

    fpkm = (
        counts_float.mul(1_000_000_000)
        .div(lengths, axis="index")
        .div(library_sizes, axis="columns")
    )

    return fpkm.fillna(0.0)


def analyze_gene_expression(
    expression_matrix: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize gene expression across samples.

    Accepts non-negative raw counts or normalized expression values.
    Returns one row per gene, preserving the input gene order.
    """
    validated_matrix = _validate_expression_matrix(expression_matrix)

    expression_summary = pd.DataFrame(
        {
            "mean_expression": validated_matrix.mean(axis=1),
            "median_expression": validated_matrix.median(axis=1),
            "min_expression": validated_matrix.min(axis=1),
            "max_expression": validated_matrix.max(axis=1),
            "total_expression": validated_matrix.sum(axis=1),
            "expressed_samples": validated_matrix.gt(0).sum(axis=1),
        },
        index=validated_matrix.index,
    )

    expression_summary.index.name = validated_matrix.index.name

    return expression_summary


def calculate_log2_fold_change(
    expression_matrix: pd.DataFrame,
    condition_a_samples: list[str],
    condition_b_samples: list[str],
    pseudocount: float = 1.0,
) -> pd.DataFrame:
    """Calculate descriptive log2 fold changes between two sample groups.

    The calculation compares condition B against condition A:

        log2((mean_condition_b + pseudocount)
             / (mean_condition_a + pseudocount))

    This function does not perform statistical differential-expression testing.
    """
    validated_matrix = _validate_expression_matrix(expression_matrix)

    if not isinstance(condition_a_samples, list) or not condition_a_samples:
        raise ValueError("condition_a_samples must be a non-empty list.")

    if not isinstance(condition_b_samples, list) or not condition_b_samples:
        raise ValueError("condition_b_samples must be a non-empty list.")

    for group_name, samples in (
        ("condition_a_samples", condition_a_samples),
        ("condition_b_samples", condition_b_samples),
    ):
        if any(not isinstance(sample, str) or not sample.strip() for sample in samples):
            raise ValueError(f"{group_name} must contain non-empty sample names.")

        if len(samples) != len(set(samples)):
            raise ValueError(f"{group_name} must not contain duplicate samples.")

    overlap = set(condition_a_samples).intersection(condition_b_samples)

    if overlap:
        raise ValueError(
            f"Condition sample groups must not overlap: {', '.join(sorted(overlap))}."
        )

    requested_samples = set(condition_a_samples + condition_b_samples)
    missing_samples = requested_samples.difference(validated_matrix.columns)

    if missing_samples:
        raise ValueError(
            "Samples not found in expression matrix: "
            f"{', '.join(sorted(missing_samples))}."
        )

    if (
        isinstance(pseudocount, bool)
        or not isinstance(pseudocount, (int, float))
        or not pd.notna(pseudocount)
        or pseudocount <= 0
        or pseudocount == float("inf")
    ):
        raise ValueError("pseudocount must be a positive finite number.")

    mean_a = validated_matrix[condition_a_samples].mean(axis=1)
    mean_b = validated_matrix[condition_b_samples].mean(axis=1)

    fold_changes = pd.DataFrame(
        {
            "mean_condition_a": mean_a,
            "mean_condition_b": mean_b,
            "log2_fold_change": ((mean_b + pseudocount) / (mean_a + pseudocount)).map(
                lambda ratio: math.log2(ratio)
            ),
        },
        index=validated_matrix.index,
    )

    fold_changes.index.name = validated_matrix.index.name

    return fold_changes
