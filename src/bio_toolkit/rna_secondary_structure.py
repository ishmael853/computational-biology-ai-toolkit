"""RNA secondary structure analysis using dot-bracket notation."""


def parse_dot_bracket(structure):
    """Parse dot-bracket notation into 1-based base-pair coordinates."""
    if not isinstance(structure, str):
        raise TypeError("structure must be a string.")

    if not structure:
        raise ValueError("structure cannot be empty.")

    invalid = set(structure) - set(".()")
    if invalid:
        raise ValueError(f"Invalid dot-bracket symbols: {', '.join(sorted(invalid))}")

    stack = []
    base_pairs = []

    for position, symbol in enumerate(structure, start=1):
        if symbol == "(":
            stack.append(position)
        elif symbol == ")":
            if not stack:
                raise ValueError(
                    "Unbalanced structure: unexpected closing parenthesis."
                )
            opening_position = stack.pop()
            base_pairs.append((opening_position, position))

    if stack:
        raise ValueError("Unbalanced structure: unmatched opening parenthesis.")

    return sorted(base_pairs)


RNA_NUCLEOTIDE_SETS = {
    "A": frozenset("A"),
    "C": frozenset("C"),
    "G": frozenset("G"),
    "U": frozenset("U"),
    "R": frozenset("AG"),
    "Y": frozenset("CU"),
    "S": frozenset("GC"),
    "W": frozenset("AU"),
    "K": frozenset("GU"),
    "M": frozenset("AC"),
    "B": frozenset("CGU"),
    "D": frozenset("AGU"),
    "H": frozenset("ACU"),
    "V": frozenset("ACG"),
    "N": frozenset("ACGU"),
}

CANONICAL_PAIRS = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G")}
WOBBLE_PAIRS = {("G", "U"), ("U", "G")}


def validate_rna_structure(sequence, structure):
    """Validate RNA sequence, dot-bracket structure, and possible base pairs."""
    if not isinstance(sequence, str):
        raise TypeError("sequence must be a string.")

    normalized = sequence.upper().strip()

    if not normalized:
        raise ValueError("RNA sequence cannot be empty.")

    if any(character.isspace() for character in normalized):
        raise ValueError("RNA sequence cannot contain internal whitespace.")

    invalid = set(normalized) - set(RNA_NUCLEOTIDE_SETS)
    if invalid:
        raise ValueError(f"Invalid RNA characters: {', '.join(sorted(invalid))}")

    base_pairs = parse_dot_bracket(structure)

    if len(normalized) != len(structure):
        raise ValueError("RNA sequence and structure lengths must match.")

    for left, right in base_pairs:
        left_bases = RNA_NUCLEOTIDE_SETS[normalized[left - 1]]
        right_bases = RNA_NUCLEOTIDE_SETS[normalized[right - 1]]

        possible_pairs = {
            (left_base, right_base)
            for left_base in left_bases
            for right_base in right_bases
        }

        if not possible_pairs.intersection(CANONICAL_PAIRS | WOBBLE_PAIRS):
            raise ValueError(f"Incompatible base pair at positions {left} and {right}.")

    return {
        "sequence": normalized,
        "structure": structure,
        "base_pairs": base_pairs,
        "base_pair_count": len(base_pairs),
    }


def analyze_rna_stems(structure):
    """Identify contiguous RNA stems and terminal hairpin loops."""
    base_pairs = parse_dot_bracket(structure)
    pair_set = set(base_pairs)
    stems = []
    visited = set()

    for pair in base_pairs:
        if pair in visited:
            continue

        left, right = pair

        stem_pairs = []
        current_left, current_right = left, right

        while (current_left, current_right) in pair_set:
            current_pair = (current_left, current_right)
            stem_pairs.append(current_pair)
            visited.add(current_pair)
            current_left += 1
            current_right -= 1

        stems.append(
            {
                "start": left,
                "end": right,
                "length": len(stem_pairs),
                "pairs": stem_pairs,
            }
        )

    hairpin_loops = []

    for left, right in base_pairs:
        has_nested_pair = any(
            inner_left > left and inner_right < right
            for inner_left, inner_right in pair_set
        )

        if not has_nested_pair and right - left > 1:
            hairpin_loops.append(
                {
                    "start": left + 1,
                    "end": right - 1,
                    "length": right - left - 1,
                    "closing_pair": (left, right),
                }
            )

    return {
        "stems": stems,
        "stem_count": len(stems),
        "hairpin_loops": hairpin_loops,
        "hairpin_loop_count": len(hairpin_loops),
    }


def analyze_rna_secondary_structure(sequence_id, sequence, structure):
    """Generate an integrated report for a supplied RNA secondary structure."""
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise ValueError("sequence_id must be a non-empty string.")

    validation = validate_rna_structure(sequence, structure)
    normalized = validation["sequence"]
    base_pairs = validation["base_pairs"]
    stem_analysis = analyze_rna_stems(structure)

    canonical_count = 0
    wobble_count = 0
    ambiguous_count = 0

    for left, right in base_pairs:
        left_symbol = normalized[left - 1]
        right_symbol = normalized[right - 1]

        if (
            len(RNA_NUCLEOTIDE_SETS[left_symbol]) > 1
            or len(RNA_NUCLEOTIDE_SETS[right_symbol]) > 1
        ):
            ambiguous_count += 1
            continue

        pair = (left_symbol, right_symbol)

        if pair in CANONICAL_PAIRS:
            canonical_count += 1
        elif pair in WOBBLE_PAIRS:
            wobble_count += 1

    sequence_length = len(normalized)
    paired_count = len(base_pairs) * 2
    unpaired_count = sequence_length - paired_count

    return {
        "sequence_id": sequence_id.strip(),
        "sequence": normalized,
        "structure": structure,
        "sequence_length": sequence_length,
        "base_pair_count": len(base_pairs),
        "paired_nucleotide_count": paired_count,
        "unpaired_nucleotide_count": unpaired_count,
        "paired_percentage": round(paired_count / sequence_length * 100, 2),
        "canonical_pair_count": canonical_count,
        "wobble_pair_count": wobble_count,
        "ambiguous_pair_count": ambiguous_count,
        "stem_count": stem_analysis["stem_count"],
        "stems": stem_analysis["stems"],
        "hairpin_loop_count": stem_analysis["hairpin_loop_count"],
        "hairpin_loops": stem_analysis["hairpin_loops"],
    }
