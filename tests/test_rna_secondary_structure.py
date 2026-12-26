import pytest

from bio_toolkit.rna_secondary_structure import (
    analyze_rna_secondary_structure,
    analyze_rna_stems,
    parse_dot_bracket,
    validate_rna_structure,
)


@pytest.mark.parametrize(
    ("structure", "expected"),
    [
        ("....", []),
        ("((...))", [(1, 7), (2, 6)]),
        (".((..)).", [(2, 7), (3, 6)]),
        ("((..((...))..))", [(1, 15), (2, 14), (5, 11), (6, 10)]),
        ("()", [(1, 2)]),
        ("(.(.).)", [(1, 7), (3, 5)]),
    ],
)
def test_parse_dot_bracket_valid_structures(structure, expected):
    assert parse_dot_bracket(structure) == expected


@pytest.mark.parametrize("structure", ["", "abc", "....x", "[()]"])
def test_parse_dot_bracket_rejects_invalid_input(structure):
    with pytest.raises(ValueError):
        parse_dot_bracket(structure)


@pytest.mark.parametrize("structure", [")", "(()", "())", "((..)", "())("])
def test_parse_dot_bracket_rejects_unbalanced_parentheses(structure):
    with pytest.raises(ValueError, match="Unbalanced"):
        parse_dot_bracket(structure)


@pytest.mark.parametrize("structure", [None, 123, [], (), {}])
def test_parse_dot_bracket_rejects_non_string_input(structure):
    with pytest.raises(TypeError, match="structure must be a string"):
        parse_dot_bracket(structure)


@pytest.mark.parametrize(
    ("sequence", "structure", "expected_count"),
    [
        ("AUGCAU", "((..))", 2),
        ("GCAUGC", "((..))", 2),
        ("GUAU", "(..)", 1),
        ("AUGC", "....", 0),
        ("NNNN", "(())", 2),
        ("AUGC", "....", 0),
    ],
)
def test_validate_rna_structure_accepts_valid_inputs(
    sequence, structure, expected_count
):
    result = validate_rna_structure(sequence, structure)
    assert result["sequence"] == sequence
    assert result["structure"] == structure
    assert result["base_pair_count"] == expected_count


@pytest.mark.parametrize(
    ("sequence", "structure"),
    [
        (
            "AAAA",
            "(..)",
        ),
        ("AAAA", "(())"),
        ("AUGC", "((.)"),
    ],
)
def test_validate_rna_structure_rejects_invalid_pairing_or_length(sequence, structure):
    with pytest.raises(ValueError):
        validate_rna_structure(sequence, structure)


@pytest.mark.parametrize("sequence", ["", "   ", "AUG X", "AUGT", "XYZ"])
def test_validate_rna_structure_rejects_invalid_sequences(sequence):
    with pytest.raises(ValueError):
        validate_rna_structure(
            sequence, "...." if len(sequence) == 4 else "." * len(sequence.strip())
        )


@pytest.mark.parametrize("sequence", [None, 123, [], {}])
def test_validate_rna_structure_rejects_non_string_sequences(sequence):
    with pytest.raises(TypeError, match="sequence must be a string"):
        validate_rna_structure(sequence, "....")


def test_validate_rna_structure_normalizes_sequence():
    result = validate_rna_structure(" augc ", "....")
    assert result["sequence"] == "AUGC"


def test_validate_rna_structure_rejects_internal_whitespace():
    with pytest.raises(ValueError, match="internal whitespace"):
        validate_rna_structure("AU GC", "....")


def test_validate_rna_structure_rejects_impossible_ambiguous_pair():
    with pytest.raises(ValueError, match="Incompatible base pair"):
        validate_rna_structure("AAAA", "(..)")


def test_analyze_single_stem_and_hairpin():
    result = analyze_rna_stems("(((...)))")

    assert result["stem_count"] == 1
    assert result["stems"] == [
        {
            "start": 1,
            "end": 9,
            "length": 3,
            "pairs": [(1, 9), (2, 8), (3, 7)],
        }
    ]
    assert result["hairpin_loop_count"] == 1
    assert result["hairpin_loops"] == [
        {
            "start": 4,
            "end": 6,
            "length": 3,
            "closing_pair": (3, 7),
        }
    ]


def test_analyze_structure_without_base_pairs():
    result = analyze_rna_stems("........")

    assert result["stems"] == []
    assert result["stem_count"] == 0
    assert result["hairpin_loops"] == []
    assert result["hairpin_loop_count"] == 0


def test_analyze_multiple_independent_stems():
    result = analyze_rna_stems("((...))...((...))")

    assert result["stem_count"] == 2
    assert [stem["length"] for stem in result["stems"]] == [2, 2]
    assert result["hairpin_loop_count"] == 2


def test_analyze_nested_stems():
    result = analyze_rna_stems("((..((...))..))")

    assert result["stem_count"] == 2
    assert sorted(stem["length"] for stem in result["stems"]) == [2, 2]
    assert result["hairpin_loop_count"] == 1


def test_analyze_stem_without_hairpin_loop():
    result = analyze_rna_stems("(())")

    assert result["stem_count"] == 1
    assert result["hairpin_loop_count"] == 0


def test_analyze_structure_with_unpaired_flanking_regions():
    result = analyze_rna_stems("..(((...)))..")

    assert result["stem_count"] == 1
    assert result["stems"][0]["start"] == 3
    assert result["stems"][0]["end"] == 11
    assert result["hairpin_loop_count"] == 1


def test_integrated_secondary_structure_report():
    result = analyze_rna_secondary_structure(
        "rna001",
        "AAACCCUUU",
        "(((...)))",
    )

    assert result["sequence_id"] == "rna001"
    assert result["sequence"] == "AAACCCUUU"
    assert result["structure"] == "(((...)))"
    assert result["sequence_length"] == 9
    assert result["base_pair_count"] == 3
    assert result["paired_nucleotide_count"] == 6
    assert result["unpaired_nucleotide_count"] == 3
    assert result["paired_percentage"] == 66.67
    assert result["canonical_pair_count"] == 3
    assert result["wobble_pair_count"] == 0
    assert result["ambiguous_pair_count"] == 0
    assert result["stem_count"] == 1
    assert result["hairpin_loop_count"] == 1


def test_integrated_report_counts_canonical_pairs():
    result = analyze_rna_secondary_structure("rna002", "AAACCCUUU", "(((...)))")
    assert result["canonical_pair_count"] == 3


def test_integrated_report_counts_wobble_pairs():
    result = analyze_rna_secondary_structure("rna003", "GGGAAAUUU", "(((...)))")
    assert result["wobble_pair_count"] == 3


def test_integrated_report_counts_ambiguous_pairs():
    result = analyze_rna_secondary_structure("rna004", "NNNAAANNN", "(((...)))")
    assert result["ambiguous_pair_count"] == 3
    assert result["canonical_pair_count"] == 0
    assert result["wobble_pair_count"] == 0


def test_integrated_report_rejects_blank_sequence_id():
    with pytest.raises(ValueError, match="sequence_id"):
        analyze_rna_secondary_structure(" ", "AUGC", "....")


def test_integrated_report_rejects_invalid_structure():
    with pytest.raises(ValueError):
        analyze_rna_secondary_structure("rna005", "AAAA", "(())")


def test_integrated_report_strips_sequence_id():
    result = analyze_rna_secondary_structure(" rna006 ", "AUGC", "....")
    assert result["sequence_id"] == "rna006"


def test_validate_rna_structure_rejects_length_mismatch():
    with pytest.raises(ValueError, match="lengths must match"):
        validate_rna_structure("GCAU", "((...))")


def test_analyze_rna_stems_skips_pairs_already_in_outer_stem():
    result = analyze_rna_stems("(((...)))")

    assert result["stem_count"] == 1
    assert result["stems"][0]["length"] == 3
