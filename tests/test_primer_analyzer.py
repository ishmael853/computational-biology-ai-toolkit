import pytest
from Bio.Seq import Seq

from bio_toolkit.primer_analyzer import (
    analyze_primer,
    calculate_primer_gc_content,
    calculate_primer_pair_metrics,
    calculate_primer_tm,
    design_primers,
    validate_primer,
)


@pytest.mark.parametrize(
    "primer",
    ["ATGCGTACGTAGCTAGCT", Seq("ATGCGTACGTAGCTAGCT")],
)
def test_validate_primer_returns_uppercase_sequence(primer):
    assert validate_primer(primer) == "ATGCGTACGTAGCTAGCT"


@pytest.mark.parametrize(
    "primer",
    ["", "ATGCGTACGTAGCTAGC", "ATGCGTACGTAGCTAGCTAGCTAGCT"],
)
def test_validate_primer_rejects_invalid_length(primer):
    with pytest.raises(ValueError):
        validate_primer(primer)


@pytest.mark.parametrize(
    "primer",
    ["ATGCGTACGTAGCTAGCN", "ATGCGTACGTAGCTAGC-"],
)
def test_validate_primer_rejects_invalid_symbols(primer):
    with pytest.raises(ValueError):
        validate_primer(primer)


def test_validate_primer_rejects_non_string_input():
    with pytest.raises(TypeError):
        validate_primer(123)


def test_validate_primer_supports_custom_length_limits():
    assert validate_primer("ATGC", min_length=4, max_length=4) == "ATGC"


def test_calculate_primer_gc_content():
    assert calculate_primer_gc_content("ATGCGTACGTAGCTAGCT") == pytest.approx(50.0)


def test_calculate_primer_gc_content_for_all_gc():
    assert calculate_primer_gc_content("GCGCGCGCGCGCGCGCGC") == 100.0


def test_calculate_primer_gc_content_for_all_at():
    assert calculate_primer_gc_content("ATATATATATATATATAT") == 0.0


def test_calculate_primer_tm_uses_wallace_rule():
    assert calculate_primer_tm("ATGCGTACGTAGCTAGCT") == 54


@pytest.mark.parametrize("primer", ["ATGCN", "ATGC-"])
def test_primer_calculations_reject_ambiguous_or_invalid_bases(primer):
    with pytest.raises(ValueError):
        calculate_primer_gc_content(primer)

    with pytest.raises(ValueError):
        calculate_primer_tm(primer)


def test_analyze_primer_returns_expected_metrics():
    result = analyze_primer("ATGCGTACGTAGCTAGCT")

    assert result["sequence"] == "ATGCGTACGTAGCTAGCT"
    assert result["length"] == 18
    assert result["gc_content"] == pytest.approx(50.0)
    assert result["melting_temperature"] == 54
    assert result["valid"] is True


def test_analyze_primer_supports_biopython_sequences():
    result = analyze_primer(Seq("ATGCGTACGTAGCTAGCT"))

    assert result["sequence"] == "ATGCGTACGTAGCTAGCT"
    assert result["valid"] is True


def test_analyze_primer_rejects_invalid_sequence():
    with pytest.raises(ValueError):
        analyze_primer("ATGCGTACGTAGCTAGN")


def test_calculate_primer_pair_metrics_returns_expected_values():
    result = calculate_primer_pair_metrics(
        "ATGCGTACGTAGCTAGCT",
        "GATCTAGCGATACGTACG",
    )

    assert result["forward_gc_content"] == 50.0
    assert result["reverse_gc_content"] == 50.0
    assert result["gc_content_difference"] == 0.0
    assert result["forward_tm"] == 54
    assert result["reverse_tm"] == 54
    assert result["tm_difference"] == 0
    assert isinstance(result["three_prime_complementarity"], int)
    assert isinstance(result["compatible"], bool)


def test_calculate_primer_pair_metrics_rejects_invalid_primers():
    with pytest.raises(ValueError):
        calculate_primer_pair_metrics(
            "ATGCGTACGTAGCTAGN",
            "GATCTAGCGATACGTACG",
        )


def test_calculate_primer_pair_metrics_rejects_non_string_inputs():
    with pytest.raises(TypeError):
        calculate_primer_pair_metrics(
            123,
            "GATCTAGCGATACGTACG",
        )


def test_design_primers_finds_expected_pair():
    forward = "ATGCGTACGTAGCTAGCT"
    reverse = "ACGATTCGAGTACGATCA"
    spacer = "A" * 70
    template = forward + spacer + str(Seq(reverse).reverse_complement())

    results = design_primers(
        template,
        min_length=18,
        max_length=18,
        min_gc=40,
        max_gc=60,
        min_tm=50,
        max_tm=60,
        min_amplicon_size=100,
        max_amplicon_size=110,
        max_results=1000,
    )

    matching = [
        result
        for result in results
        if result["forward_primer"] == forward and result["reverse_primer"] == reverse
    ]

    assert matching
    result = matching[0]

    assert result["forward_start"] == 1
    assert result["forward_end"] == 18
    assert result["reverse_start"] == 89
    assert result["reverse_end"] == 106
    assert result["amplicon_size"] == 106


def test_design_primers_returns_empty_when_no_candidates_match():
    results = design_primers(
        "ATATATATATATATATATATATATATATATATATATATAT",
        min_length=18,
        max_length=18,
        min_gc=40,
        max_gc=60,
    )

    assert results == []


def test_design_primers_rejects_invalid_template():
    with pytest.raises(ValueError):
        design_primers("ATGCGTACGTAGCTAGN")


def test_design_primers_rejects_non_string_template():
    with pytest.raises(TypeError):
        design_primers(123)


def test_primer_pair_metrics_detects_reverse_primer_three_prime_complementarity():
    forward = "ATGCGGGGGTTACGTACA"
    reverse_complement = "GGGGGATATATATATATC"
    reverse = str(Seq(reverse_complement).reverse_complement())

    result = calculate_primer_pair_metrics(forward, reverse)

    assert result["three_prime_complementarity"] >= 5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_length": 0},
        {"min_length": 20, "max_length": 18},
        {"min_gc": -1},
        {"min_gc": 70, "max_gc": 60},
        {"max_gc": 101},
        {"min_tm": -1},
        {"min_tm": 60, "max_tm": 50},
        {"min_amplicon_size": 0},
        {"min_amplicon_size": 200, "max_amplicon_size": 100},
        {"max_results": 0},
    ],
)
def test_design_primers_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        design_primers("ATGC" * 50, **kwargs)


@pytest.mark.parametrize("template", ["", "   "])
def test_design_primers_rejects_empty_template(template):
    with pytest.raises(ValueError, match="Template cannot be empty"):
        design_primers(template)


def test_validate_primer_rejects_invalid_length_limits():
    with pytest.raises(ValueError, match="Invalid primer length limits"):
        validate_primer("ATGC", min_length=0)

    with pytest.raises(ValueError, match="Invalid primer length limits"):
        validate_primer("ATGC", min_length=5, max_length=4)


def test_validate_primer_rejects_whitespace_only_sequence():
    with pytest.raises(ValueError, match="Primer cannot be empty"):
        validate_primer("   ")


def test_design_primers_supports_biopython_sequence():
    template = Seq("ATGCGTACGTAGCTAGCT" + "A" * 70 + "TGATCGTACTCGAATCGT")
    results = design_primers(
        template,
        min_length=18,
        max_length=18,
        min_gc=40,
        max_gc=60,
        min_tm=50,
        max_tm=60,
        min_amplicon_size=100,
        max_amplicon_size=110,
    )
    assert isinstance(results, list)
