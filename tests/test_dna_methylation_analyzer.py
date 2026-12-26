import pytest

from bio_toolkit.dna_methylation_analyzer import (
    _validate_methylation_calls,
    analyze_dna_methylation,
    analyze_methylation_regions,
    calculate_methylation_percentage,
    find_cpg_sites,
)


@pytest.mark.parametrize(
    ("sequence", "expected"),
    [
        ("ACGT", [2]),
        ("AACGTT", [3]),
        ("CGCG", [1, 3]),
        ("AAAAAA", []),
        ("GCGCGC", [2, 4]),
        ("acgtt", [2]),
    ],
)
def test_find_cpg_sites(sequence, expected):
    assert find_cpg_sites(sequence) == expected


def test_find_cpg_sites_ignores_surrounding_whitespace():
    assert find_cpg_sites("  AACGTT  ") == [3]


@pytest.mark.parametrize("sequence", ["", "   "])
def test_rejects_empty_sequences(sequence):
    with pytest.raises(ValueError, match="must not be empty"):
        find_cpg_sites(sequence)


@pytest.mark.parametrize("sequence", ["ACGTX", "ATGN", "1234"])
def test_rejects_invalid_dna_symbols(sequence):
    with pytest.raises(ValueError, match="invalid DNA symbols"):
        find_cpg_sites(sequence)


@pytest.mark.parametrize("sequence", [None, 123, ["A", "C", "G"]])
def test_rejects_non_string_sequences(sequence):
    with pytest.raises(TypeError, match="sequence must be a string"):
        find_cpg_sites(sequence)


@pytest.mark.parametrize(
    ("calls", "expected"),
    [
        ({1: 1, 2: 0}, 50.0),
        ({1: 1, 2: 1, 3: 1}, 100.0),
        ({1: 0, 2: 0}, 0.0),
        ({1: 1, 2: 0, 3: 0, 4: 1}, 50.0),
        ({}, 0.0),
    ],
)
def test_calculate_methylation_percentage(calls, expected):
    assert calculate_methylation_percentage(calls) == expected


@pytest.mark.parametrize("calls", [None, [], "invalid", 123])
def test_rejects_non_mapping_methylation_calls(calls):
    with pytest.raises(TypeError, match="calls must be a mapping"):
        calculate_methylation_percentage(calls)


@pytest.mark.parametrize(
    "calls",
    [
        {1: 2},
        {1: -1},
        {1: 0.5},
        {1: "1"},
        {1: True},
        {1: False},
    ],
)
def test_rejects_invalid_methylation_values(calls):
    with pytest.raises(ValueError, match="integer 0 or 1"):
        calculate_methylation_percentage(calls)


def test_validate_methylation_calls_accepts_valid_cpg_positions():
    sequence = "ACGTCG"
    calls = {2: 1, 5: 0}

    assert _validate_methylation_calls(sequence, calls) == calls


@pytest.mark.parametrize(
    "calls",
    [
        {1: 1},
        {3: 1},
        {0: 1},
        {7: 0},
    ],
)
def test_validate_methylation_calls_rejects_invalid_positions(calls):
    with pytest.raises(ValueError):
        _validate_methylation_calls("ACGTCG", calls)


@pytest.mark.parametrize("position", ["2", 2.0, True])
def test_validate_methylation_calls_rejects_non_integer_positions(position):
    with pytest.raises(TypeError, match="positions must be integers"):
        _validate_methylation_calls("ACGTCG", {position: 1})


@pytest.mark.parametrize("value", [2, -1, 0.5, "1", True, False])
def test_validate_methylation_calls_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="integer 0 or 1"):
        _validate_methylation_calls("ACGTCG", {2: value})


def test_validate_methylation_calls_accepts_empty_mapping():
    assert _validate_methylation_calls("ACGTCG", {}) == {}


def test_analyze_methylation_regions_reports_window_metrics():
    result = analyze_methylation_regions(
        "ACGTCGACG",
        {2: 1, 5: 0, 8: 1},
        window_size=3,
    )

    assert result == [
        {
            "start": 1,
            "end": 3,
            "cpg_sites": 1,
            "covered_sites": 1,
            "methylated_sites": 1,
            "unmethylated_sites": 0,
            "methylation_percentage": 100.0,
        },
        {
            "start": 4,
            "end": 6,
            "cpg_sites": 1,
            "covered_sites": 1,
            "methylated_sites": 0,
            "unmethylated_sites": 1,
            "methylation_percentage": 0.0,
        },
        {
            "start": 7,
            "end": 9,
            "cpg_sites": 1,
            "covered_sites": 1,
            "methylated_sites": 1,
            "unmethylated_sites": 0,
            "methylation_percentage": 100.0,
        },
    ]


def test_analyze_methylation_regions_handles_missing_calls():
    result = analyze_methylation_regions("ACGTCG", {}, window_size=3)

    assert len(result) == 2
    assert result[0]["cpg_sites"] == 1
    assert result[0]["covered_sites"] == 0
    assert result[0]["methylation_percentage"] is None


def test_analyze_methylation_regions_supports_sliding_windows():
    result = analyze_methylation_regions(
        "ACGTCGACG",
        {2: 1, 5: 0, 8: 1},
        window_size=4,
        step_size=2,
    )

    assert [(region["start"], region["end"]) for region in result] == [
        (1, 4),
        (3, 6),
        (5, 8),
    ]


def test_analyze_methylation_regions_excludes_incomplete_trailing_window():
    result = analyze_methylation_regions("ACGTCGA", {2: 1, 5: 0}, window_size=3)

    assert [(region["start"], region["end"]) for region in result] == [
        (1, 3),
        (4, 6),
    ]


@pytest.mark.parametrize("window_size", [0, -1, 1.5, True, 10])
def test_analyze_methylation_regions_rejects_invalid_window_size(window_size):
    with pytest.raises(ValueError, match="window_size"):
        analyze_methylation_regions("ACGTCG", {}, window_size=window_size)


@pytest.mark.parametrize("step_size", [0, -1, 1.5, True])
def test_analyze_methylation_regions_rejects_invalid_step_size(step_size):
    with pytest.raises(ValueError, match="step_size"):
        analyze_methylation_regions(
            "ACGTCG",
            {},
            window_size=3,
            step_size=step_size,
        )


def test_analyze_dna_methylation_generates_complete_report():
    result = analyze_dna_methylation(
        "sample-001",
        "ACGTCGACG",
        {2: 1, 5: 0, 8: 1},
        window_size=3,
    )

    assert result["sequence_id"] == "sample-001"
    assert result["sequence_length"] == 9
    assert result["cpg_site_count"] == 3
    assert result["covered_cpg_sites"] == 3
    assert result["coverage_percentage"] == 100.0
    assert result["methylated_sites"] == 2
    assert result["unmethylated_sites"] == 1
    assert result["methylation_percentage"] == pytest.approx(66.6666667)
    assert len(result["regions"]) == 3


def test_analyze_dna_methylation_reports_partial_coverage():
    result = analyze_dna_methylation(
        "sample-002",
        "ACGTCG",
        {2: 1},
        window_size=3,
    )

    assert result["cpg_site_count"] == 2
    assert result["covered_cpg_sites"] == 1
    assert result["coverage_percentage"] == 50.0
    assert result["methylation_percentage"] == 100.0


def test_analyze_dna_methylation_handles_empty_calls():
    result = analyze_dna_methylation(
        "sample-003",
        "ACGTCG",
        {},
        window_size=3,
    )

    assert result["covered_cpg_sites"] == 0
    assert result["coverage_percentage"] == 0.0
    assert result["methylation_percentage"] is None


def test_analyze_dna_methylation_handles_sequences_without_cpg_sites():
    result = analyze_dna_methylation(
        "sample-004",
        "ATATAT",
        {},
        window_size=3,
    )

    assert result["cpg_site_count"] == 0
    assert result["coverage_percentage"] == 0.0
    assert result["methylation_percentage"] is None


@pytest.mark.parametrize("sequence_id", ["", " ", "   "])
def test_analyze_dna_methylation_rejects_empty_sequence_id(sequence_id):
    with pytest.raises(ValueError, match="sequence_id must not be empty"):
        analyze_dna_methylation(sequence_id, "ACG", {}, window_size=3)


def test_analyze_dna_methylation_rejects_non_string_sequence_id():
    with pytest.raises(TypeError, match="sequence_id must be a string"):
        analyze_dna_methylation(None, "ACG", {}, window_size=3)


@pytest.mark.parametrize("calls", [None, [], "invalid", 123])
def test_validate_methylation_calls_rejects_non_mapping_calls(calls):
    with pytest.raises(TypeError, match="calls must be a mapping"):
        _validate_methylation_calls("ACGTCG", calls)
