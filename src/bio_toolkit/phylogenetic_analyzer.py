from collections.abc import Mapping
from io import StringIO
from math import isfinite
from pathlib import Path

from Bio import Phylo, SeqIO
from Bio.Align import MultipleSeqAlignment
from Bio.Phylo.BaseTree import Tree
from Bio.Phylo.NewickIO import NewickError
from Bio.Phylo.TreeConstruction import (
    DistanceCalculator,
    DistanceTreeConstructor,
)
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

IUPAC_DNA = frozenset("ACGTRYSWKMBDHVN-")


def _normalize_sequences(sequences: Mapping[str, str | Seq]) -> list[SeqRecord]:
    if not isinstance(sequences, Mapping):
        raise TypeError("sequences must be a dictionary of identifiers and sequences")

    if len(sequences) < 2:
        raise ValueError("At least two sequences are required")

    records = []
    lengths = set()

    for identifier, sequence in sequences.items():
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("Sequence identifiers must be non-empty strings")

        if not isinstance(sequence, (str, Seq)):
            raise TypeError(f"Sequence {identifier!r} must be a string or Bio.Seq")

        normalized = str(sequence).upper().strip()

        if not normalized:
            raise ValueError(f"Sequence {identifier!r} cannot be empty")

        invalid = set(normalized) - IUPAC_DNA
        if invalid:
            raise ValueError(
                f"Invalid DNA characters in {identifier!r}: "
                f"{', '.join(sorted(invalid))}"
            )

        lengths.add(len(normalized))
        records.append(
            SeqRecord(Seq(normalized), id=identifier.strip(), description="")
        )

    if len(lengths) != 1:
        raise ValueError("All sequences must have equal lengths (aligned sequences)")

    if len({record.id for record in records}) != len(records):
        raise ValueError("Sequence identifiers must be unique")

    return records


def calculate_distance_matrix(
    sequences: Mapping[str, str | Seq],
) -> dict[str, dict[str, float]]:
    records = _normalize_sequences(sequences)
    alignment = MultipleSeqAlignment(records)
    calculator = DistanceCalculator("identity")
    matrix = calculator.get_distance(alignment)

    return {
        name: {other: float(matrix[name, other]) for other in matrix.names}
        for name in matrix.names
    }


def construct_phylogenetic_tree(
    sequences: Mapping[str, str | Seq],
    method: str = "nj",
) -> Tree:
    if method not in ("nj", "upgma"):
        raise ValueError("method must be 'nj' or 'upgma'")

    records = _normalize_sequences(sequences)
    alignment = MultipleSeqAlignment(records)
    calculator = DistanceCalculator("identity")
    distance_matrix = calculator.get_distance(alignment)
    constructor = DistanceTreeConstructor()

    if method == "nj":
        return constructor.nj(distance_matrix)

    return constructor.upgma(distance_matrix)


def build_tree_fasta(
    file_path: str | Path,
    method: str = "nj",
) -> Tree:
    if method not in ("nj", "upgma"):
        raise ValueError("method must be 'nj' or 'upgma'")

    records = list(SeqIO.parse(file_path, "fasta"))

    if len(records) < 2:
        raise ValueError("FASTA file must contain at least two sequences")

    sequences: dict[str, str] = {record.id: str(record.seq) for record in records}
    return construct_phylogenetic_tree(sequences, method)


def parse_newick(newick: str) -> Tree:
    if not isinstance(newick, str):
        raise TypeError("newick must be a string")

    if not newick.strip():
        raise ValueError("Newick content cannot be empty")

    try:
        tree = Phylo.read(StringIO(newick), "newick")
    except (ValueError, TypeError, NewickError) as error:
        raise ValueError("Invalid Newick tree") from error

    if len(tree.get_terminals()) < 2:
        raise ValueError("Newick tree must contain at least two terminal taxa")

    return tree


def write_newick(tree: Tree) -> str:
    if not isinstance(tree, Tree):
        raise TypeError("tree must be a Bio.Phylo Tree")

    output = StringIO()
    Phylo.write(tree, output, "newick")
    return output.getvalue().strip()


def get_tree_statistics(tree: Tree) -> dict[str, int | float | bool]:
    if not isinstance(tree, Tree):
        raise TypeError("tree must be a Bio.Phylo Tree")

    terminals = tree.get_terminals()
    internal_nodes = tree.get_nonterminals()
    depths = tree.depths()

    total_branch_length = sum(
        clade.branch_length or 0.0
        for clade in tree.find_clades()
        if clade is not tree.root
    )

    tree_height = max(
        (depths[terminal] for terminal in terminals),
        default=0.0,
    )

    if not isfinite(total_branch_length) or not isfinite(tree_height):
        raise ValueError("Tree contains non-finite branch lengths")

    return {
        "terminal_count": len(terminals),
        "internal_node_count": len(internal_nodes),
        "total_branch_length": float(total_branch_length),
        "tree_height": float(tree_height),
        "is_bifurcating": tree.is_bifurcating(),
        "is_rooted": tree.rooted,
    }
