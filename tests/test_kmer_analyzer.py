from pathlib import Path

import pytest

from bio_toolkit import (
    analyze_kmer_fasta,
    analyze_kmer_sizes,
    analyze_kmers,
    compare_kmer_profiles,
    count_kmers,
)


def test_count_kmers_overlapping():
    assert count_kmers("ATATAT", 3) == {"ATA": 2, "TAT": 2}


def test_count_kmers_case_insensitive():
    assert count_kmers("atatat", 3) == {"ATA": 2, "TAT": 2}


def test_count_kmers_single_window():
    assert count_kmers("ATGC", 4) == {"ATGC": 1}


def test_count_kmers_returns_sorted_keys():
    assert list(count_kmers("TTTAAA", 2)) == ["AA", "TA", "TT"]


def test_count_kmers_with_iupac_symbols():
    assert count_kmers("ANNT", 2) == {"AN": 1, "NN": 1, "NT": 1}


@pytest.mark.parametrize("k", [0, -1])
def test_count_kmers_rejects_non_positive_k(k):
    with pytest.raises(ValueError, match="greater than zero"):
        count_kmers("ATGC", k)


@pytest.mark.parametrize("k", [None, 1.5, "2", True])
def test_count_kmers_rejects_non_integer_k(k):
    with pytest.raises(TypeError, match="k must be an integer"):
        count_kmers("ATGC", k)


def test_count_kmers_rejects_k_larger_than_sequence():
    with pytest.raises(ValueError, match="cannot exceed sequence length"):
        count_kmers("AT", 3)


@pytest.mark.parametrize("sequence", [None, 123, ["A", "T"]])
def test_count_kmers_rejects_invalid_sequence_type(sequence):
    with pytest.raises(TypeError, match="sequence must be a string"):
        count_kmers(sequence, 1)


@pytest.mark.parametrize("sequence", ["", "   "])
def test_count_kmers_rejects_empty_sequence(sequence):
    with pytest.raises(ValueError, match="cannot be empty"):
        count_kmers(sequence, 1)


def test_count_kmers_rejects_invalid_symbols():
    with pytest.raises(ValueError, match="Invalid DNA characters"):
        count_kmers("ATGX", 2)


def test_count_kmers_rejects_non_boolean_canonicalization():
    with pytest.raises(TypeError, match="must be a boolean"):
        count_kmers("ATGC", 2, 1)


def test_count_kmers_canonicalizes_reverse_complements():
    assert count_kmers(
        "ATATAT",
        3,
        canonicalize_reverse_complements=True,
    ) == {"ATA": 4}


def test_analyze_kmers_basic_result():
    result = analyze_kmers("sample", "ATATAT", 3)

    assert result == {
        "sequence_id": "sample",
        "sequence_length": 6,
        "k": 3,
        "canonicalized": False,
        "total_kmers": 4,
        "unique_kmers": 2,
        "repeated_kmers": 2,
        "counts": {"ATA": 2, "TAT": 2},
        "frequencies": {"ATA": 50.0, "TAT": 50.0},
        "repeated": {"ATA": 2, "TAT": 2},
    }


def test_analyze_kmers_frequency_denominator():
    result = analyze_kmers("sample", "AAAAA", 2)

    assert result["total_kmers"] == 4
    assert result["frequencies"] == {"AA": 100.0}


def test_analyze_kmers_unique_kmers():
    result = analyze_kmers("sample", "ATGC", 2)

    assert result["unique_kmers"] == 3
    assert result["repeated_kmers"] == 0
    assert result["repeated"] == {}


def test_analyze_kmers_preserves_sequence_id():
    result = analyze_kmers("  sample  ", "ATGC", 2)

    assert result["sequence_id"] == "  sample  "


@pytest.mark.parametrize("sequence_id", [None, 123, "", "   "])
def test_analyze_kmers_rejects_invalid_sequence_id(sequence_id):
    with pytest.raises(ValueError, match="sequence_id must be a non-empty string"):
        analyze_kmers(sequence_id, "ATGC", 2)


def test_analyze_kmers_canonicalization():
    result = analyze_kmers(
        "sample",
        "ATATAT",
        3,
        canonicalize_reverse_complements=True,
    )

    assert result["counts"] == {"ATA": 4}
    assert result["canonicalized"] is True


def test_analyze_kmer_sizes():
    results = analyze_kmer_sizes("sample", "ATATAT", [1, 2, 3])

    assert [result["k"] for result in results] == [1, 2, 3]
    assert [result["total_kmers"] for result in results] == [6, 5, 4]


def test_analyze_kmer_sizes_preserves_requested_order():
    results = analyze_kmer_sizes("sample", "ATATAT", [3, 1, 2])

    assert [result["k"] for result in results] == [3, 1, 2]


@pytest.mark.parametrize("k_values", [None, [], ()])
def test_analyze_kmer_sizes_rejects_invalid_k_values(k_values):
    with pytest.raises(ValueError, match="non-empty list"):
        analyze_kmer_sizes("sample", "ATGC", k_values)


def test_analyze_kmer_sizes_rejects_duplicate_values():
    with pytest.raises(ValueError, match="unique"):
        analyze_kmer_sizes("sample", "ATGC", [2, 2])


def test_analyze_kmer_fasta(tmp_path: Path):
    fasta = tmp_path / "sequences.fasta"
    fasta.write_text(
        ">sequence_1\nATATAT\n>sequence_2\nGGGG\n",
        encoding="utf-8",
    )

    results = analyze_kmer_fasta(fasta, 2)

    assert len(results) == 2
    assert results[0]["sequence_id"] == "sequence_1"
    assert results[0]["counts"] == {"AT": 3, "TA": 2}
    assert results[1]["sequence_id"] == "sequence_2"
    assert results[1]["counts"] == {"GG": 3}


def test_analyze_kmer_fasta_with_canonicalization(tmp_path: Path):
    fasta = tmp_path / "sequences.fasta"
    fasta.write_text(">sequence_1\nATATAT\n", encoding="utf-8")

    results = analyze_kmer_fasta(
        fasta,
        3,
        canonicalize_reverse_complements=True,
    )

    assert results[0]["counts"] == {"ATA": 4}


def test_analyze_kmer_fasta_rejects_empty_file(tmp_path: Path):
    fasta = tmp_path / "empty.fasta"
    fasta.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="No FASTA sequences found"):
        analyze_kmer_fasta(fasta, 1)


def test_compare_kmer_profiles_identical():
    profile = analyze_kmers("sample", "ATATAT", 2)

    result = compare_kmer_profiles(profile, profile)

    assert result["intersection_size"] == 2
    assert result["union_size"] == 2
    assert result["jaccard_similarity"] == 1.0
    assert result["shared_kmers"] == ["AT", "TA"]
    assert result["unique_to_a"] == []
    assert result["unique_to_b"] == []


def test_compare_kmer_profiles_disjoint():
    profile_a = analyze_kmers("a", "AAAA", 2)
    profile_b = analyze_kmers("b", "CCCC", 2)

    result = compare_kmer_profiles(profile_a, profile_b)

    assert result["intersection_size"] == 0
    assert result["union_size"] == 2
    assert result["jaccard_similarity"] == 0.0


def test_compare_kmer_profiles_partial_overlap():
    profile_a = analyze_kmers("a", "AAT", 2)
    profile_b = analyze_kmers("b", "ATC", 2)

    result = compare_kmer_profiles(profile_a, profile_b)

    assert result["shared_kmers"] == ["AT"]
    assert result["unique_to_a"] == ["AA"]
    assert result["unique_to_b"] == ["TC"]
    assert result["jaccard_similarity"] == 0.3333


@pytest.mark.parametrize(
    ("profile_a", "profile_b", "message"),
    [
        (None, {}, "dictionary"),
        ({}, {}, "missing required fields"),
        (
            {"k": 2, "canonicalized": False, "counts": {}},
            {"k": 3, "canonicalized": False, "counts": {}},
            "same k value",
        ),
        (
            {"k": 2, "canonicalized": False, "counts": {}},
            {"k": 2, "canonicalized": True, "counts": {}},
            "canonicalization setting",
        ),
    ],
)
def test_compare_kmer_profiles_rejects_incompatible_profiles(
    profile_a,
    profile_b,
    message,
):
    with pytest.raises((TypeError, ValueError), match=message):
        compare_kmer_profiles(profile_a, profile_b)


def test_compare_kmer_profiles_rejects_invalid_counts():
    profile_a = {"k": 2, "canonicalized": False, "counts": {"AT": 0}}
    profile_b = {"k": 2, "canonicalized": False, "counts": {"AT": 1}}

    with pytest.raises(ValueError, match="positive integers"):
        compare_kmer_profiles(profile_a, profile_b)


def test_compare_kmer_profiles_rejects_invalid_kmer():
    profile_a = {"k": 2, "canonicalized": False, "counts": {"AX": 1}}
    profile_b = {"k": 2, "canonicalized": False, "counts": {"AT": 1}}

    with pytest.raises(ValueError, match="invalid k-mer"):
        compare_kmer_profiles(profile_a, profile_b)
