import pytest
from Bio.Seq import Seq

from bio_toolkit.restriction_analyzer import (
    calculate_restriction_fragments,
    find_restriction_sites,
    simulate_restriction_digest,
)


def test_find_ecori_recognition_site():
    result = find_restriction_sites("AAGAATTCTT", "EcoRI")
    assert len(result) == 1
    assert result[0]["enzyme"] == "EcoRI"
    assert result[0]["recognition_site"] == "GAATTC"
    assert result[0]["start"] == 3
    assert result[0]["end"] == 8


def test_find_restriction_sites_accepts_seq():
    result = find_restriction_sites(Seq("AAGAATTCTT"), "EcoRI")
    assert len(result) == 1


def test_find_restriction_sites_accepts_multiple_enzymes():
    result = find_restriction_sites("AAGAATTCAAGCTT", ["EcoRI", "HindIII"])
    assert {item["enzyme"] for item in result} == {"EcoRI", "HindIII"}


def test_find_restriction_sites_returns_empty_when_no_site():
    assert find_restriction_sites("AAAAAAAAAA", "EcoRI") == []


def test_find_restriction_sites_reports_cut_positions():
    result = find_restriction_sites("AAGAATTCTT", "EcoRI")
    assert result[0]["cut_positions"] == [4, 2]


def test_find_restriction_sites_reports_type_iis_cut_positions():
    sequence = "AAAAAAGGTCTCAAAAAAAA"
    result = find_restriction_sites(sequence, "BsaI")
    assert len(result) == 1
    assert result[0]["cut_positions"] == [14, 12]


def test_find_restriction_sites_circular_sequence():
    result = find_restriction_sites("AAGAATTCTT", "EcoRI", circular=True)
    assert len(result) == 1


def test_simulate_single_enzyme_digest():
    result = simulate_restriction_digest("AAGAATTCTT", "EcoRI")
    assert result["fragment_sizes"] == [4, 6]
    assert result["total_length"] == 10


def test_simulate_digest_accepts_multiple_enzymes():
    result = simulate_restriction_digest("AAGAATTCAAGCTT", ["EcoRI", "HindIII"])
    assert result["total_length"] == 14
    assert len(result["fragment_sizes"]) == 3


def test_simulate_digest_circular_sequence():
    result = simulate_restriction_digest("AAGAATTCTT", "EcoRI", circular=True)
    assert result["fragment_sizes"] == [10]


def test_calculate_restriction_fragments_returns_sequences():
    result = calculate_restriction_fragments("AAGAATTCTT", "EcoRI")
    assert [fragment["sequence"] for fragment in result] == ["AAGA", "ATTCTT"]
    assert [fragment["length"] for fragment in result] == [4, 6]


@pytest.mark.parametrize("sequence", ["", "   ", "ATGX"])
def test_invalid_sequences_raise_value_error(sequence):
    with pytest.raises(ValueError):
        find_restriction_sites(sequence, "EcoRI")


@pytest.mark.parametrize("enzyme", ["", "NotAnEnzyme", "ecori"])
def test_invalid_enzyme_names_raise_value_error(enzyme):
    with pytest.raises(ValueError):
        find_restriction_sites("AAGAATTCTT", enzyme)


def test_invalid_sequence_type_raises_type_error():
    with pytest.raises(TypeError):
        find_restriction_sites(123, "EcoRI")


def test_invalid_circular_flag_raises_type_error():
    with pytest.raises(TypeError):
        find_restriction_sites("AAGAATTCTT", "EcoRI", circular="yes")


def test_empty_enzyme_collection_raises_value_error():
    with pytest.raises(ValueError):
        find_restriction_sites("AAGAATTCTT", [])


def test_duplicate_enzymes_are_removed():
    result = find_restriction_sites("AAGAATTCTT", ["EcoRI", "EcoRI"])
    assert len(result) == 1


def test_digest_preserves_total_sequence_length():
    sequence = "AAGAATTCAAGCTT"
    fragments = calculate_restriction_fragments(sequence, ["EcoRI", "HindIII"])
    assert sum(item["length"] for item in fragments) == len(sequence)


def test_rejects_non_iterable_enzymes():
    with pytest.raises(TypeError, match="iterable"):
        find_restriction_sites("ATGC", 123)


def test_rejects_non_string_enzyme_name():
    with pytest.raises(TypeError, match="must be a string"):
        find_restriction_sites("ATGC", ["EcoRI", 123])


def test_digest_rejects_non_boolean_circular_flag():
    with pytest.raises(TypeError, match="circular must be a boolean"):
        simulate_restriction_digest("ATGC", "EcoRI", circular="yes")


def test_circular_digest_without_cuts_returns_one_fragment():
    result = simulate_restriction_digest("ATGC", "EcoRI", circular=True)

    assert result["fragment_sizes"] == [4]
    assert result["fragment_count"] == 1


def test_circular_digest_with_multiple_cuts_preserves_sequence_length():
    sequence = "GAATTCAAGAATTC"

    result = simulate_restriction_digest(sequence, "EcoRI", circular=True)
    fragments = calculate_restriction_fragments(sequence, "EcoRI", circular=True)

    assert result["fragment_count"] == 2
    assert sum(fragment["length"] for fragment in fragments) == len(sequence)
    assert len(fragments) == 2


def test_circular_fragment_calculation_without_cuts_returns_original_sequence():
    sequence = "ATGC"

    fragments = calculate_restriction_fragments(sequence, "EcoRI", circular=True)

    assert fragments == [{"sequence": sequence, "length": len(sequence)}]


def test_rejects_enzyme_missing_from_biopython_module(monkeypatch):
    from Bio.Restriction import Restriction_Dictionary

    from bio_toolkit import restriction_analyzer

    monkeypatch.setitem(
        Restriction_Dictionary.rest_dict,
        "SyntheticEnzyme",
        {},
    )
    monkeypatch.setattr(
        restriction_analyzer.Restriction,
        "SyntheticEnzyme",
        None,
        raising=False,
    )

    with pytest.raises(ValueError, match="Unknown restriction enzyme"):
        find_restriction_sites("ATGC", "SyntheticEnzyme")


def test_wraps_circular_recognition_site_end_coordinate():
    from bio_toolkit.restriction_analyzer import _find_cuts

    class SyntheticEnzyme:
        site = "GAATTC"
        fst5 = 1
        fst3 = -1
        ovhg = -4
        ovhgseq = "AATT"

        @staticmethod
        def search(sequence, linear=True):
            return [2]

        @staticmethod
        def is_palindromic():
            return True

        @staticmethod
        def is_blunt():
            return False

        def __str__(self):
            return "SyntheticEnzyme"

    sites = _find_cuts("ATGC", [SyntheticEnzyme()], circular=True)

    assert sites[0]["start"] == 1
    assert sites[0]["end"] == 2


def test_ecori_site_reports_overhang_metadata():
    result = find_restriction_sites("AAGAATTCTT", "EcoRI")

    assert result[0]["overhang"] == -4
    assert result[0]["overhang_sequence"] == "AATT"
    assert result[0]["is_blunt"] is False


def test_blunt_enzyme_reports_no_overhang():
    result = find_restriction_sites("AACCCGGGTT", "SmaI")

    assert result[0]["overhang"] == 0
    assert result[0]["overhang_sequence"] == ""
    assert result[0]["is_blunt"] is True
