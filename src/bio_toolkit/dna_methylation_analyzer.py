from collections.abc import Mapping

VALID_DNA_BASES = frozenset("ACGT")


def _validate_sequence(sequence: str) -> str:
    """Validate and normalize an unambiguous DNA sequence."""
    if not isinstance(sequence, str):
        raise TypeError("sequence must be a string.")

    normalized = sequence.upper().strip()

    if not normalized:
        raise ValueError("sequence must not be empty.")

    invalid = set(normalized) - VALID_DNA_BASES
    if invalid:
        raise ValueError(f"sequence contains invalid DNA symbols: {sorted(invalid)}")

    return normalized


def find_cpg_sites(sequence: str) -> list[int]:
    """Return 1-based positions of cytosines in CpG dinucleotides."""
    normalized = _validate_sequence(sequence)

    return [
        index + 1
        for index in range(len(normalized) - 1)
        if normalized[index : index + 2] == "CG"
    ]


def calculate_methylation_percentage(calls: Mapping[int, int]) -> float:
    """Calculate the percentage of observed CpG sites that are methylated."""
    if not isinstance(calls, Mapping):
        raise TypeError("calls must be a mapping of positions to binary values.")

    if not calls:
        return 0.0

    values = list(calls.values())

    if any(type(value) is not int or value not in (0, 1) for value in values):
        raise ValueError("methylation calls must contain only integer 0 or 1.")

    methylated = sum(values)
    return (methylated / len(values)) * 100.0


def _validate_methylation_calls(
    sequence: str,
    calls: Mapping[int, int],
) -> dict[int, int]:
    """Validate methylation calls against CpG cytosine positions."""
    if not isinstance(calls, Mapping):
        raise TypeError("calls must be a mapping of positions to binary values.")

    cpg_positions = set(find_cpg_sites(sequence))
    validated: dict[int, int] = {}

    for position, value in calls.items():
        if type(position) is not int:
            raise TypeError("methylation call positions must be integers.")

        if not 1 <= position <= len(sequence):
            raise ValueError("methylation call position is outside the sequence.")

        if position not in cpg_positions:
            raise ValueError("methylation call position must identify a CpG cytosine.")

        if type(value) is not int or value not in (0, 1):
            raise ValueError("methylation calls must contain only integer 0 or 1.")

        validated[position] = value

    return validated


def analyze_methylation_regions(
    sequence: str,
    calls: Mapping[int, int],
    window_size: int,
    step_size: int | None = None,
) -> list[dict[str, int | float | None]]:
    """Analyze CpG methylation calls across non-overlapping or sliding windows."""
    normalized = _validate_sequence(sequence)
    validated_calls = _validate_methylation_calls(normalized, calls)

    if type(window_size) is not int or window_size <= 0:
        raise ValueError("window_size must be a positive integer.")

    if window_size > len(normalized):
        raise ValueError("window_size cannot exceed sequence length.")

    if step_size is None:
        step_size = window_size
    elif type(step_size) is not int or step_size <= 0:
        raise ValueError("step_size must be a positive integer.")

    cpg_positions = find_cpg_sites(normalized)
    regions: list[dict[str, int | float | None]] = []

    for start in range(1, len(normalized) - window_size + 2, step_size):
        end = start + window_size - 1
        region_cpgs = [
            position for position in cpg_positions if start <= position <= end
        ]
        observed = [
            validated_calls[position]
            for position in region_cpgs
            if position in validated_calls
        ]
        methylated = sum(observed)
        unmethylated = len(observed) - methylated

        regions.append(
            {
                "start": start,
                "end": end,
                "cpg_sites": len(region_cpgs),
                "covered_sites": len(observed),
                "methylated_sites": methylated,
                "unmethylated_sites": unmethylated,
                "methylation_percentage": (
                    methylated / len(observed) * 100.0 if observed else None
                ),
            }
        )

    return regions


def analyze_dna_methylation(
    sequence_id: str,
    sequence: str,
    calls: Mapping[int, int],
    window_size: int = 100,
) -> dict[
    str,
    str | int | float | None | list[dict[str, int | float | None]],
]:
    """Generate an integrated DNA methylation analysis report."""
    if not isinstance(sequence_id, str):
        raise TypeError("sequence_id must be a string.")

    normalized_id = sequence_id.strip()
    if not normalized_id:
        raise ValueError("sequence_id must not be empty.")

    normalized_sequence = _validate_sequence(sequence)
    validated_calls = _validate_methylation_calls(
        normalized_sequence,
        calls,
    )

    cpg_positions = find_cpg_sites(normalized_sequence)
    observed = list(validated_calls.values())
    methylated = sum(observed)
    unmethylated = len(observed) - methylated

    coverage_percentage = (
        len(observed) / len(cpg_positions) * 100.0 if cpg_positions else 0.0
    )
    methylation_percentage = methylated / len(observed) * 100.0 if observed else None

    regions = analyze_methylation_regions(
        normalized_sequence,
        validated_calls,
        window_size,
    )

    return {
        "sequence_id": normalized_id,
        "sequence_length": len(normalized_sequence),
        "cpg_site_count": len(cpg_positions),
        "covered_cpg_sites": len(observed),
        "coverage_percentage": coverage_percentage,
        "methylated_sites": methylated,
        "unmethylated_sites": unmethylated,
        "methylation_percentage": methylation_percentage,
        "regions": regions,
    }
