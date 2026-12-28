import math
from pathlib import Path

import pandas as pd
import pytest

from bio_toolkit.transcriptomics_analyzer import (
    _validate_expression_matrix,
    load_expression_matrix,
)


def test_load_csv_expression_matrix(tmp_path: Path) -> None:
    path = tmp_path / "counts.csv"
    path.write_text(
        "gene_id,sample_1,sample_2\nGENE1,10,20\nGENE2,30,40\n",
        encoding="utf-8",
    )

    result = load_expression_matrix(path)

    assert result.index.tolist() == ["GENE1", "GENE2"]
    assert result.columns.tolist() == ["sample_1", "sample_2"]
    assert result.loc["GENE1", "sample_1"] == 10
    assert result.index.name == "gene_id"


def test_load_tsv_expression_matrix(tmp_path: Path) -> None:
    path = tmp_path / "counts.tsv"
    path.write_text(
        "gene_id\tsample_1\tsample_2\nGENE1\t10\t20\n",
        encoding="utf-8",
    )

    result = load_expression_matrix(path)

    assert result.shape == (1, 2)
    assert result.loc["GENE1", "sample_2"] == 20


def test_load_expression_matrix_with_custom_gene_column(
    tmp_path: Path,
) -> None:
    path = tmp_path / "counts.csv"
    path.write_text("id,A\nGENE1,12\n", encoding="utf-8")

    result = load_expression_matrix(path, gene_id_column="id")

    assert result.index.name == "id"


def test_load_expression_matrix_with_explicit_delimiter(
    tmp_path: Path,
) -> None:
    path = tmp_path / "counts.data"
    path.write_text("gene_id;A\nGENE1;5\n", encoding="utf-8")

    result = load_expression_matrix(path, delimiter=";")

    assert result.loc["GENE1", "A"] == 5


def test_load_expression_matrix_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_expression_matrix(tmp_path / "missing.csv")


def test_load_expression_matrix_rejects_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a file"):
        load_expression_matrix(tmp_path)


def test_load_expression_matrix_rejects_unknown_extension(
    tmp_path: Path,
) -> None:
    path = tmp_path / "counts.data"
    path.write_text("gene_id,A\nGENE1,1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Cannot infer delimiter"):
        load_expression_matrix(path)


@pytest.mark.parametrize(
    "content, message",
    [
        ("", "empty"),
        ("gene_id\nGENE1\n", "at least one sample"),
        ("gene_id,A,A\nGENE1,1,2\n", "unique"),
        ("gene_id,A\n,1\n", "missing or empty"),
        ("gene_id,A\nGENE1,1\nGENE1,2\n", "unique"),
        ("gene_id,A\nGENE1,-1\n", "negative"),
        ("gene_id,A\nGENE1,1.5\n", "integers"),
        ("gene_id,A\nGENE1,abc\n", "numeric"),
        ("gene_id,A\nGENE1,\n", "numeric|missing"),
    ],
)
def test_load_expression_matrix_rejects_invalid_input(
    tmp_path: Path,
    content: str,
    message: str,
) -> None:
    path = tmp_path / "invalid.csv"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_expression_matrix(path)


def test_load_expression_matrix_rejects_missing_gene_column(
    tmp_path: Path,
) -> None:
    path = tmp_path / "counts.csv"
    path.write_text("id,A\nGENE1,1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="was not found"):
        load_expression_matrix(path)


@pytest.mark.parametrize(
    "matrix, message",
    [
        (pd.DataFrame(), "must not be empty"),
        (
            pd.DataFrame({"sample": [1]}, index=[""]),
            "non-empty strings",
        ),
        (
            pd.DataFrame({"sample": [1]}, index=["GENE1"]),
            "finite",
        ),
    ],
)
def test_validate_expression_matrix_rejects_invalid_matrix(
    matrix: pd.DataFrame,
    message: str,
) -> None:
    if message == "finite":
        matrix = pd.DataFrame(
            {"sample": [float("inf")]},
            index=pd.Index(["GENE1"], name="gene_id"),
        )

    with pytest.raises((TypeError, ValueError), match=message):
        _validate_expression_matrix(matrix)


def test_validate_expression_matrix_rejects_negative_values() -> None:
    matrix = pd.DataFrame(
        {"sample": [-1]},
        index=pd.Index(["GENE1"], name="gene_id"),
    )

    with pytest.raises(ValueError, match="negative"):
        _validate_expression_matrix(matrix)


def test_validate_expression_matrix_rejects_fractional_raw_counts() -> None:
    matrix = pd.DataFrame(
        {"sample": [1.5]},
        index=pd.Index(["GENE1"], name="gene_id"),
    )

    with pytest.raises(ValueError, match="integers"):
        _validate_expression_matrix(matrix, require_integer_counts=True)


def test_validate_expression_matrix_accepts_valid_counts() -> None:
    matrix = pd.DataFrame(
        {"sample_1": [10, 20], "sample_2": [30, 40]},
        index=pd.Index(["GENE1", "GENE2"], name="gene_id"),
    )

    result = _validate_expression_matrix(matrix, require_integer_counts=True)

    assert result.dtypes.eq("int64").all()
    assert result.equals(matrix)


@pytest.fixture
def normalization_counts() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sample_1": [100, 100],
            "sample_2": [0, 0],
        },
        index=pd.Index(["GENE1", "GENE2"], name="gene_id"),
    )


@pytest.fixture
def normalization_lengths() -> dict[str, int]:
    return {"GENE1": 1_000, "GENE2": 2_000}


def test_calculate_tpm_values(
    normalization_counts: pd.DataFrame,
    normalization_lengths: dict[str, int],
) -> None:
    from bio_toolkit.transcriptomics_analyzer import calculate_tpm

    result = calculate_tpm(normalization_counts, normalization_lengths)

    assert result.loc["GENE1", "sample_1"] == pytest.approx(666_666.6666667)
    assert result.loc["GENE2", "sample_1"] == pytest.approx(333_333.3333333)
    assert result["sample_2"].eq(0).all()


def test_calculate_tpm_sums_to_one_million_per_nonzero_sample(
    normalization_counts: pd.DataFrame,
    normalization_lengths: dict[str, int],
) -> None:
    from bio_toolkit.transcriptomics_analyzer import calculate_tpm

    result = calculate_tpm(normalization_counts, normalization_lengths)

    assert result["sample_1"].sum() == pytest.approx(1_000_000)
    assert result["sample_2"].sum() == 0


def test_calculate_tpm_preserves_matrix_structure(
    normalization_counts: pd.DataFrame,
    normalization_lengths: dict[str, int],
) -> None:
    from bio_toolkit.transcriptomics_analyzer import calculate_tpm

    result = calculate_tpm(normalization_counts, normalization_lengths)

    assert result.index.equals(normalization_counts.index)
    assert result.columns.equals(normalization_counts.columns)
    assert result.dtypes.map(pd.api.types.is_float_dtype).all()


def test_calculate_fpkm_values(
    normalization_counts: pd.DataFrame,
    normalization_lengths: dict[str, int],
) -> None:
    from bio_toolkit.transcriptomics_analyzer import calculate_fpkm

    result = calculate_fpkm(normalization_counts, normalization_lengths)

    assert result.loc["GENE1", "sample_1"] == pytest.approx(500_000)
    assert result.loc["GENE2", "sample_1"] == pytest.approx(250_000)
    assert result["sample_2"].eq(0).all()


def test_calculate_fpkm_preserves_matrix_structure(
    normalization_counts: pd.DataFrame,
    normalization_lengths: dict[str, int],
) -> None:
    from bio_toolkit.transcriptomics_analyzer import calculate_fpkm

    result = calculate_fpkm(normalization_counts, normalization_lengths)

    assert result.index.equals(normalization_counts.index)
    assert result.columns.equals(normalization_counts.columns)
    assert result.dtypes.map(pd.api.types.is_float_dtype).all()


@pytest.mark.parametrize(
    "lengths, error_type, message",
    [
        ({"GENE1": 1_000}, ValueError, "missing"),
        (
            {"GENE1": 1_000, "GENE2": 2_000, "GENE3": 3_000},
            ValueError,
            "unknown",
        ),
        ({"GENE1": 1_000, "GENE2": 0}, ValueError, "greater than zero"),
        ({"GENE1": 1_000, "GENE2": -2_000}, ValueError, "greater than zero"),
        ({"GENE1": 1_000, "GENE2": float("inf")}, ValueError, "finite"),
        ({"GENE1": 1_000, "GENE2": float("nan")}, ValueError, "missing"),
        ({"GENE1": 1_000, "GENE2": "invalid"}, ValueError, "numeric"),
        (["GENE1", "GENE2"], TypeError, "mapping or pandas Series"),
    ],
)
def test_calculate_tpm_rejects_invalid_gene_lengths(
    normalization_counts: pd.DataFrame,
    lengths: object,
    error_type: type[Exception],
    message: str,
) -> None:
    from bio_toolkit.transcriptomics_analyzer import calculate_tpm

    with pytest.raises(error_type, match=message):
        calculate_tpm(normalization_counts, lengths)  # type: ignore[arg-type]


def test_calculate_fpkm_rejects_invalid_gene_lengths(
    normalization_counts: pd.DataFrame,
) -> None:
    from bio_toolkit.transcriptomics_analyzer import calculate_fpkm

    with pytest.raises(ValueError, match="missing"):
        calculate_fpkm(normalization_counts, {"GENE1": 1_000})


def test_calculate_tpm_accepts_gene_lengths_as_series(
    normalization_counts: pd.DataFrame,
) -> None:
    from bio_toolkit.transcriptomics_analyzer import calculate_tpm

    lengths = pd.Series(
        [2_000, 1_000],
        index=["GENE2", "GENE1"],
    )

    result = calculate_tpm(normalization_counts, lengths)

    assert result["sample_1"].sum() == pytest.approx(1_000_000)


def test_calculate_tpm_rejects_duplicate_gene_length_ids(
    normalization_counts: pd.DataFrame,
) -> None:
    from bio_toolkit.transcriptomics_analyzer import calculate_tpm

    lengths = pd.Series(
        [1_000, 2_000, 3_000],
        index=["GENE1", "GENE1", "GENE2"],
    )

    with pytest.raises(ValueError, match="must be unique"):
        calculate_tpm(normalization_counts, lengths)


def test_calculate_tpm_rejects_fractional_counts(
    normalization_lengths: dict[str, int],
) -> None:
    from bio_toolkit.transcriptomics_analyzer import calculate_tpm

    counts = pd.DataFrame(
        {"sample_1": [1.5]},
        index=pd.Index(["GENE1"], name="gene_id"),
    )

    with pytest.raises(ValueError, match="integers"):
        calculate_tpm(counts, {"GENE1": normalization_lengths["GENE1"]})


def test_analyze_gene_expression_calculates_all_metrics() -> None:
    from bio_toolkit.transcriptomics_analyzer import analyze_gene_expression

    matrix = pd.DataFrame(
        {
            "sample_1": [10, 0, 5],
            "sample_2": [20, 0, 5],
            "sample_3": [30, 0, 0],
        },
        index=pd.Index(["GENE1", "GENE2", "GENE3"], name="gene_id"),
    )

    result = analyze_gene_expression(matrix)

    assert result.loc["GENE1", "mean_expression"] == pytest.approx(20)
    assert result.loc["GENE1", "median_expression"] == pytest.approx(20)
    assert result.loc["GENE1", "min_expression"] == 10
    assert result.loc["GENE1", "max_expression"] == 30
    assert result.loc["GENE1", "total_expression"] == 60
    assert result.loc["GENE1", "expressed_samples"] == 3

    assert result.loc["GENE2", "mean_expression"] == 0
    assert result.loc["GENE2", "expressed_samples"] == 0

    assert result.loc["GENE3", "mean_expression"] == pytest.approx(10 / 3)
    assert result.loc["GENE3", "median_expression"] == 5
    assert result.loc["GENE3", "expressed_samples"] == 2


def test_analyze_gene_expression_preserves_gene_order() -> None:
    from bio_toolkit.transcriptomics_analyzer import analyze_gene_expression

    matrix = pd.DataFrame(
        {"sample_1": [5.5, 10.25, 0.0]},
        index=pd.Index(["GENE3", "GENE1", "GENE2"], name="gene_id"),
    )

    result = analyze_gene_expression(matrix)

    assert result.index.tolist() == ["GENE3", "GENE1", "GENE2"]


def test_analyze_gene_expression_accepts_normalized_values() -> None:
    from bio_toolkit.transcriptomics_analyzer import analyze_gene_expression

    matrix = pd.DataFrame(
        {"sample_1": [1.25], "sample_2": [2.75]},
        index=pd.Index(["GENE1"], name="gene_id"),
    )

    result = analyze_gene_expression(matrix)

    assert result.loc["GENE1", "mean_expression"] == pytest.approx(2.0)
    assert result.loc["GENE1", "total_expression"] == pytest.approx(4.0)


def test_analyze_gene_expression_rejects_negative_values() -> None:
    from bio_toolkit.transcriptomics_analyzer import analyze_gene_expression

    matrix = pd.DataFrame(
        {"sample_1": [-1]},
        index=pd.Index(["GENE1"], name="gene_id"),
    )

    with pytest.raises(ValueError, match="negative"):
        analyze_gene_expression(matrix)


def test_analyze_gene_expression_rejects_non_finite_values() -> None:
    from bio_toolkit.transcriptomics_analyzer import analyze_gene_expression

    matrix = pd.DataFrame(
        {"sample_1": [float("inf")]},
        index=pd.Index(["GENE1"], name="gene_id"),
    )

    with pytest.raises(ValueError, match="finite"):
        analyze_gene_expression(matrix)


def test_analyze_gene_expression_rejects_empty_matrix() -> None:
    from bio_toolkit.transcriptomics_analyzer import analyze_gene_expression

    with pytest.raises(ValueError, match="must not be empty"):
        analyze_gene_expression(pd.DataFrame())


def test_calculate_log2_fold_change_values() -> None:
    from bio_toolkit.transcriptomics_analyzer import calculate_log2_fold_change

    matrix = pd.DataFrame(
        {
            "control_1": [10, 20, 0],
            "control_2": [10, 20, 0],
            "treated_1": [30, 10, 0],
            "treated_2": [30, 10, 0],
        },
        index=pd.Index(["GENE1", "GENE2", "GENE3"], name="gene_id"),
    )

    result = calculate_log2_fold_change(
        matrix,
        ["control_1", "control_2"],
        ["treated_1", "treated_2"],
    )

    assert result.loc["GENE1", "mean_condition_a"] == 10
    assert result.loc["GENE1", "mean_condition_b"] == 30
    assert result.loc["GENE1", "log2_fold_change"] == pytest.approx(
        math.log2(31 / 11),
    )
    assert result.loc["GENE2", "log2_fold_change"] == pytest.approx(
        -0.9328858041,
    )
    assert result.loc["GENE3", "log2_fold_change"] == 0


def test_calculate_log2_fold_change_custom_pseudocount() -> None:
    from bio_toolkit.transcriptomics_analyzer import calculate_log2_fold_change

    matrix = pd.DataFrame(
        {"control": [0], "treated": [3]},
        index=pd.Index(["GENE1"], name="gene_id"),
    )

    result = calculate_log2_fold_change(
        matrix,
        ["control"],
        ["treated"],
        pseudocount=0.5,
    )

    assert result.loc["GENE1", "log2_fold_change"] == pytest.approx(
        math.log2(7),
    )


def test_calculate_log2_fold_change_preserves_gene_order() -> None:
    from bio_toolkit.transcriptomics_analyzer import calculate_log2_fold_change

    matrix = pd.DataFrame(
        {"control": [1, 2], "treated": [2, 4]},
        index=pd.Index(["GENE2", "GENE1"], name="gene_id"),
    )

    result = calculate_log2_fold_change(matrix, ["control"], ["treated"])

    assert result.index.tolist() == ["GENE2", "GENE1"]


@pytest.mark.parametrize(
    "group_a, group_b, message",
    [
        ([], ["treated"], "condition_a_samples"),
        (["control"], [], "condition_b_samples"),
        (["control", "control"], ["treated"], "duplicate"),
        (["control"], ["treated", "treated"], "duplicate"),
        (["control"], ["control"], "overlap"),
        (["missing"], ["treated"], "not found"),
        (["control"], ["missing"], "not found"),
        ([1], ["treated"], "non-empty sample names"),
    ],
)
def test_calculate_log2_fold_change_rejects_invalid_groups(
    group_a: list[str],
    group_b: list[str],
    message: str,
) -> None:
    from bio_toolkit.transcriptomics_analyzer import calculate_log2_fold_change

    matrix = pd.DataFrame(
        {"control": [10], "treated": [20]},
        index=pd.Index(["GENE1"], name="gene_id"),
    )

    with pytest.raises(ValueError, match=message):
        calculate_log2_fold_change(matrix, group_a, group_b)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "pseudocount",
    [0, -1, float("nan"), float("inf"), float("-inf"), True],
)
def test_calculate_log2_fold_change_rejects_invalid_pseudocount(
    pseudocount: float,
) -> None:
    from bio_toolkit.transcriptomics_analyzer import calculate_log2_fold_change

    matrix = pd.DataFrame(
        {"control": [10], "treated": [20]},
        index=pd.Index(["GENE1"], name="gene_id"),
    )

    with pytest.raises(ValueError, match="positive finite"):
        calculate_log2_fold_change(
            matrix,
            ["control"],
            ["treated"],
            pseudocount=pseudocount,
        )


def test_calculate_log2_fold_change_rejects_negative_expression() -> None:
    from bio_toolkit.transcriptomics_analyzer import calculate_log2_fold_change

    matrix = pd.DataFrame(
        {"control": [-1], "treated": [20]},
        index=pd.Index(["GENE1"], name="gene_id"),
    )

    with pytest.raises(ValueError, match="negative"):
        calculate_log2_fold_change(matrix, ["control"], ["treated"])


def test_calculate_log2_fold_change_accepts_normalized_expression() -> None:
    from bio_toolkit.transcriptomics_analyzer import calculate_log2_fold_change

    matrix = pd.DataFrame(
        {"control": [1.5], "treated": [3.5]},
        index=pd.Index(["GENE1"], name="gene_id"),
    )

    result = calculate_log2_fold_change(
        matrix,
        ["control"],
        ["treated"],
    )

    assert result.loc["GENE1", "mean_condition_a"] == pytest.approx(1.5)
    assert result.loc["GENE1", "mean_condition_b"] == pytest.approx(3.5)
    assert result.loc["GENE1", "log2_fold_change"] == pytest.approx(
        math.log2(4.5 / 2.5),
    )
