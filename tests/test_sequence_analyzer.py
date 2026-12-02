import pytest

from src.bio_toolkit.sequence_analyzer import analyze_sequence


def test_sequence_length():
    result = analyze_sequence("test_001", "ATGC")
    assert result["length"] == 4


def test_gc_content():
    result = analyze_sequence("test_002", "GGCCAT")
    assert result["GC_content"] == 66.67


def test_invalid_sequence():
    with pytest.raises(ValueError):
        analyze_sequence("test_003", "ATGX")


def test_empty_sequence():
    with pytest.raises(ValueError):
        analyze_sequence("test_004", "")


def test_ambiguous_nucleotide_n():
    result = analyze_sequence("test_n", "ATGCN")
    assert result["GC_content"] == 50.0
    assert result["ambiguous_count"] == 1


def test_ambiguity_symbol_s():
    result = analyze_sequence("test_s", "SSSS")
    assert result["GC_content"] == 100.0


def test_ambiguity_symbol_w():
    result = analyze_sequence("test_w", "WWWW")
    assert result["GC_content"] == 0.0


def test_ambiguity_symbol_b():
    result = analyze_sequence("test_b", "BBBB")
    assert result["GC_content"] == 66.67


def test_ambiguity_symbol_d():
    result = analyze_sequence("test_d", "DDDD")
    assert result["GC_content"] == 33.33


def test_lowercase_ambiguous_sequence():
    result = analyze_sequence("test_lower", "atgcn")
    assert result["GC_content"] == 50.0


def test_invalid_iupac_symbol():
    import pytest

    with pytest.raises(ValueError):
        analyze_sequence("test_invalid", "ATGCX")


def test_ambiguous_sequence_count():
    result = analyze_sequence("test_count", "ATGCRYN")
    assert result["ambiguous_count"] == 3
