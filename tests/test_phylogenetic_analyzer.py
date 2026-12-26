from pathlib import Path

import pytest
from Bio.Phylo.BaseTree import Tree
from Bio.Seq import Seq

from bio_toolkit.phylogenetic_analyzer import (
    build_tree_fasta,
    calculate_distance_matrix,
    construct_phylogenetic_tree,
    get_tree_statistics,
    parse_newick,
    write_newick,
)

SEQUENCES = {
    "A": "ATGC",
    "B": "ATGT",
    "C": "TTGC",
}


def test_calculate_distance_matrix():
    matrix = calculate_distance_matrix(SEQUENCES)
    assert matrix["A"]["A"] == 0.0
    assert matrix["A"]["B"] == 0.25
    assert matrix["A"]["C"] == 0.25
    assert matrix["A"]["B"] == matrix["B"]["A"]


def test_identical_sequences_have_zero_distance():
    matrix = calculate_distance_matrix({"A": "ATGC", "B": "ATGC"})
    assert matrix["A"]["B"] == 0.0


@pytest.mark.parametrize("method", ["nj", "upgma"])
def test_construct_phylogenetic_tree(method):
    tree = construct_phylogenetic_tree(SEQUENCES, method)
    assert isinstance(tree, Tree)
    assert {tip.name for tip in tree.get_terminals()} == set(SEQUENCES)


def test_neighbor_joining_tree_is_unrooted():
    tree = construct_phylogenetic_tree(SEQUENCES, "nj")
    assert tree.rooted is False


def test_upgma_tree_is_rooted():
    tree = construct_phylogenetic_tree(SEQUENCES, "upgma")
    assert tree.rooted is True


def test_accepts_biopython_sequences():
    sequences = {"A": Seq("ATGC"), "B": Seq("ATGT")}
    tree = construct_phylogenetic_tree(sequences)
    assert len(tree.get_terminals()) == 2


def test_accepts_lowercase_sequences():
    tree = construct_phylogenetic_tree({"A": "atgc", "B": "ATGT"})
    assert len(tree.get_terminals()) == 2


def test_accepts_iupac_ambiguity_codes():
    tree = construct_phylogenetic_tree({"A": "ATGRYN", "B": "ATGCYN", "C": "ATGTNN"})
    assert len(tree.get_terminals()) == 3


def test_rejects_non_dictionary_sequences():
    with pytest.raises(TypeError, match="dictionary"):
        construct_phylogenetic_tree([("A", "ATGC"), ("B", "ATGT")])


def test_rejects_fewer_than_two_sequences():
    with pytest.raises(ValueError, match="At least two"):
        construct_phylogenetic_tree({"A": "ATGC"})


@pytest.mark.parametrize("sequences", [{"A": "", "B": ""}, {"A": "  ", "B": "  "}])
def test_rejects_empty_sequences(sequences):
    with pytest.raises(ValueError, match="cannot be empty"):
        construct_phylogenetic_tree(sequences)


def test_rejects_invalid_sequence_type():
    with pytest.raises(TypeError, match="string or Bio.Seq"):
        construct_phylogenetic_tree({"A": 123, "B": "ATGC"})


def test_rejects_invalid_sequence_characters():
    with pytest.raises(ValueError, match="Invalid DNA characters"):
        construct_phylogenetic_tree({"A": "ATGX", "B": "ATGC"})


def test_rejects_unequal_sequence_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        construct_phylogenetic_tree({"A": "ATGC", "B": "ATG"})


def test_rejects_empty_sequence_identifier():
    with pytest.raises(ValueError, match="identifiers"):
        construct_phylogenetic_tree({"": "ATGC", "B": "ATGC"})


def test_rejects_duplicate_normalized_identifiers():
    with pytest.raises(ValueError, match="unique"):
        construct_phylogenetic_tree({"A": "ATGC", " A ": "ATGT"})


@pytest.mark.parametrize("method", ["invalid", "", None])
def test_rejects_invalid_tree_method(method):
    with pytest.raises(ValueError, match="method"):
        construct_phylogenetic_tree(SEQUENCES, method)


def test_build_tree_from_fasta(tmp_path: Path):
    fasta = tmp_path / "sequences.fasta"
    fasta.write_text(
        ">A\nATGC\n>B\nATGT\n>C\nTTGC\n",
        encoding="utf-8",
    )

    tree = build_tree_fasta(fasta)
    assert {tip.name for tip in tree.get_terminals()} == set(SEQUENCES)


@pytest.mark.parametrize("method", ["nj", "upgma"])
def test_build_fasta_supports_tree_methods(tmp_path: Path, method):
    fasta = tmp_path / "sequences.fasta"
    fasta.write_text(">A\nATGC\n>B\nATGT\n", encoding="utf-8")

    tree = build_tree_fasta(fasta, method)
    assert len(tree.get_terminals()) == 2


def test_fasta_requires_two_sequences(tmp_path: Path):
    fasta = tmp_path / "single.fasta"
    fasta.write_text(">A\nATGC\n", encoding="utf-8")

    with pytest.raises(ValueError, match="at least two"):
        build_tree_fasta(fasta)


def test_fasta_rejects_empty_file(tmp_path: Path):
    fasta = tmp_path / "empty.fasta"
    fasta.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="at least two"):
        build_tree_fasta(fasta)


def test_parse_newick():
    tree = parse_newick("((A:0.1,B:0.2):0.3,C:0.4);")
    assert {tip.name for tip in tree.get_terminals()} == {"A", "B", "C"}


def test_parse_newick_requires_two_taxa():
    with pytest.raises(ValueError, match="at least two"):
        parse_newick("(A:0.1);")


def test_parse_newick_rejects_empty_content():
    with pytest.raises(ValueError, match="cannot be empty"):
        parse_newick("   ")


def test_parse_newick_rejects_non_string():
    with pytest.raises(TypeError, match="newick"):
        parse_newick(None)


def test_parse_newick_rejects_invalid_content():
    with pytest.raises(ValueError, match="Invalid Newick"):
        parse_newick("((A:0.1,B:0.2)")


def test_write_newick():
    tree = construct_phylogenetic_tree(SEQUENCES)
    newick = write_newick(tree)
    assert newick.endswith(";")
    assert {tip.name for tip in parse_newick(newick).get_terminals()} == set(SEQUENCES)


def test_write_newick_rejects_invalid_tree():
    with pytest.raises(TypeError, match="Bio.Phylo Tree"):
        write_newick("not a tree")


def test_tree_statistics():
    tree = parse_newick("((A:0.1,B:0.2):0.3,C:0.4);")
    stats = get_tree_statistics(tree)

    assert stats["terminal_count"] == 3
    assert stats["internal_node_count"] == 2
    assert stats["total_branch_length"] == pytest.approx(1.0)
    assert stats["tree_height"] == pytest.approx(0.5)
    assert stats["is_rooted"] is False


def test_statistics_reject_invalid_tree():
    with pytest.raises(TypeError, match="Bio.Phylo Tree"):
        get_tree_statistics("not a tree")


def test_statistics_for_constructed_tree():
    tree = construct_phylogenetic_tree(SEQUENCES)
    stats = get_tree_statistics(tree)

    assert stats["terminal_count"] == 3
    assert stats["internal_node_count"] >= 1
    assert stats["total_branch_length"] >= 0
