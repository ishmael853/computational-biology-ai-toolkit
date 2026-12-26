import pytest

from bio_toolkit.genome_analyzer import (
    analyze_genome,
    analyze_genome_fasta,
    calculate_at_skew,
    calculate_gc_skew,
    calculate_gc_windows,
)


def test_analyze_genome_basic_composition():
    result = analyze_genome("genome_001", "AATTGGCC")

    assert result["length"] == 8
    assert result["A"] == 2.0
    assert result["T"] == 2.0
    assert result["G"] == 2.0
    assert result["C"] == 2.0
    assert result["GC_content"] == 50.0
    assert result["AT_content"] == 50.0
    assert result["ambiguous_count"] == 0


def test_analyze_genome_skew():
    result = analyze_genome("genome_skew", "GGGCCATT")

    assert result["GC_skew"] == 0.2
    assert result["AT_skew"] == -0.3333


def test_analyze_genome_with_iupac_ambiguity():
    result = analyze_genome("genome_ambiguous", "AR")

    assert result["length"] == 2
    assert result["A"] == 1.5
    assert result["G"] == 0.5
    assert result["GC_content"] == 25.0
    assert result["AT_content"] == 75.0
    assert result["ambiguous_count"] == 1


def test_analyze_genome_lowercase_sequence():
    result = analyze_genome("genome_lower", "atgc")

    assert result["GC_content"] == 50.0
    assert result["AT_content"] == 50.0


def test_analyze_genome_sequence_id_is_preserved():
    result = analyze_genome("  genome_001  ", "ATGC")

    assert result["sequence_id"] == "  genome_001  "


@pytest.mark.parametrize("sequence_id", [None, 123, "", "   "])
def test_analyze_genome_rejects_invalid_sequence_id(sequence_id):
    with pytest.raises(ValueError, match="sequence_id must be a non-empty string"):
        analyze_genome(sequence_id, "ATGC")


@pytest.mark.parametrize("sequence", [None, 123, ["A", "T", "G", "C"]])
def test_analyze_genome_rejects_invalid_sequence_type(sequence):
    with pytest.raises(TypeError, match="sequence must be a string"):
        analyze_genome("genome_invalid", sequence)


@pytest.mark.parametrize("sequence", ["", "   "])
def test_analyze_genome_rejects_empty_sequence(sequence):
    with pytest.raises(ValueError, match="cannot be empty"):
        analyze_genome("genome_empty", sequence)


def test_analyze_genome_rejects_invalid_symbols():
    with pytest.raises(ValueError, match="Invalid DNA characters"):
        analyze_genome("genome_invalid", "ATGX")


def test_calculate_gc_skew_positive():
    assert calculate_gc_skew("GGGC") == 0.5


def test_calculate_gc_skew_negative():
    assert calculate_gc_skew("GCCC") == -0.5


def test_calculate_gc_skew_zero():
    assert calculate_gc_skew("GGCC") == 0.0


def test_calculate_gc_skew_undefined():
    assert calculate_gc_skew("AATT") is None


def test_calculate_at_skew_positive():
    assert calculate_at_skew("AAAT") == 0.5


def test_calculate_at_skew_negative():
    assert calculate_at_skew("ATTT") == -0.5


def test_calculate_at_skew_zero():
    assert calculate_at_skew("AATT") == 0.0


def test_calculate_at_skew_undefined():
    assert calculate_at_skew("GGCC") is None


@pytest.mark.parametrize(
    "function",
    [calculate_gc_skew, calculate_at_skew],
)
def test_skew_functions_reject_empty_sequence(function):
    with pytest.raises(ValueError, match="cannot be empty"):
        function("")


@pytest.mark.parametrize(
    "function",
    [calculate_gc_skew, calculate_at_skew],
)
def test_skew_functions_reject_invalid_type(function):
    with pytest.raises(TypeError, match="sequence must be a string"):
        function(123)


@pytest.mark.parametrize(
    "function",
    [calculate_gc_skew, calculate_at_skew],
)
def test_skew_functions_reject_invalid_symbols(function):
    with pytest.raises(ValueError, match="Invalid DNA characters"):
        function("ATGX")


def test_gc_windows_non_overlapping():
    result = calculate_gc_windows("ATGCGGAA", 4)

    assert result == [
        {"start": 1, "end": 4, "length": 4, "GC_content": 50.0},
        {"start": 5, "end": 8, "length": 4, "GC_content": 50.0},
    ]


def test_gc_windows_overlapping():
    result = calculate_gc_windows("ATGCGGAA", 4, 2)

    assert result == [
        {"start": 1, "end": 4, "length": 4, "GC_content": 50.0},
        {"start": 3, "end": 6, "length": 4, "GC_content": 100.0},
        {"start": 5, "end": 8, "length": 4, "GC_content": 50.0},
    ]


def test_gc_windows_default_step_size():
    result = calculate_gc_windows("ATGCATGC", 4)

    assert len(result) == 2


def test_gc_windows_partial_trailing_window_is_excluded():
    result = calculate_gc_windows("ATGCA", 2)

    assert result[-1]["end"] == 4
    assert len(result) == 2


def test_gc_windows_with_ambiguity():
    result = calculate_gc_windows("AR", 2)

    assert result[0]["GC_content"] == 25.0


@pytest.mark.parametrize("window_size", [0, -1])
def test_gc_windows_rejects_non_positive_window_size(window_size):
    with pytest.raises(ValueError, match="greater than zero"):
        calculate_gc_windows("ATGC", window_size)


def test_gc_windows_rejects_window_larger_than_sequence():
    with pytest.raises(ValueError, match="cannot exceed sequence length"):
        calculate_gc_windows("ATGC", 5)


@pytest.mark.parametrize("window_size", [1.5, "2", True])
def test_gc_windows_rejects_invalid_window_size_type(window_size):
    with pytest.raises(TypeError, match="window_size must be an integer"):
        calculate_gc_windows("ATGC", window_size)


@pytest.mark.parametrize("step_size", [0, -1])
def test_gc_windows_rejects_non_positive_step_size(step_size):
    with pytest.raises(ValueError, match="greater than zero"):
        calculate_gc_windows("ATGC", 2, step_size)


@pytest.mark.parametrize("step_size", [1.5, "2", True])
def test_gc_windows_rejects_invalid_step_size_type(step_size):
    with pytest.raises(TypeError, match="step_size must be an integer"):
        calculate_gc_windows("ATGC", 2, step_size)


def test_gc_windows_rejects_invalid_sequence():
    with pytest.raises(ValueError, match="Invalid DNA characters"):
        calculate_gc_windows("ATGX", 2)


def test_gc_windows_rejects_empty_sequence():
    with pytest.raises(ValueError, match="cannot be empty"):
        calculate_gc_windows("", 1)


def test_analyze_genome_fasta_multiple_records(tmp_path):
    fasta = tmp_path / "genomes.fasta"
    fasta.write_text(">genome1\nATGC\n>genome2\nGGCC\n")

    results = analyze_genome_fasta(fasta)

    assert len(results) == 2
    assert results[0]["sequence_id"] == "genome1"
    assert results[0]["GC_content"] == 50.0
    assert results[1]["sequence_id"] == "genome2"
    assert results[1]["GC_content"] == 100.0


def test_analyze_genome_fasta_empty_file(tmp_path):
    fasta = tmp_path / "empty.fasta"
    fasta.write_text("")

    with pytest.raises(ValueError, match="No FASTA sequences found"):
        analyze_genome_fasta(fasta)


def test_analyze_genome_fasta_invalid_sequence(tmp_path):
    fasta = tmp_path / "invalid.fasta"
    fasta.write_text(">genome1\nATGX\n")

    with pytest.raises(ValueError, match="Invalid DNA characters"):
        analyze_genome_fasta(fasta)


def test_analyze_genome_fasta_empty_record(tmp_path):
    fasta = tmp_path / "empty_record.fasta"
    fasta.write_text(">genome1\n")

    with pytest.raises(ValueError, match="cannot be empty"):
        analyze_genome_fasta(fasta)


def test_analyze_genome_fasta_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        analyze_genome_fasta(tmp_path / "missing.fasta")
