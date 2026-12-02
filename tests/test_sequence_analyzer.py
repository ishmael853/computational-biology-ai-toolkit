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
