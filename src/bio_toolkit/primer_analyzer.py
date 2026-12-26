from Bio.Seq import Seq


def validate_primer(
    primer: str | Seq,
    min_length: int = 18,
    max_length: int = 25,
) -> str:
    """Validate a DNA primer and return its uppercase sequence."""
    if not isinstance(primer, (str, Seq)):
        raise TypeError("Primer must be a string or Bio.Seq.Seq object.")

    if min_length < 1 or max_length < min_length:
        raise ValueError("Invalid primer length limits.")

    sequence = str(primer).strip().upper()

    if not sequence:
        raise ValueError("Primer cannot be empty.")

    if not min_length <= len(sequence) <= max_length:
        raise ValueError(
            f"Primer length must be between {min_length} and {max_length}."
        )

    if set(sequence) - set("ATGC"):
        raise ValueError("Primer must contain only unambiguous DNA bases: A, T, G, C.")

    return sequence


def calculate_primer_gc_content(primer: str | Seq) -> float:
    """Calculate the GC percentage of an unambiguous DNA primer."""
    sequence = validate_primer(primer, min_length=1, max_length=10**6)
    return (sequence.count("G") + sequence.count("C")) / len(sequence) * 100


def calculate_primer_tm(primer: str | Seq) -> int:
    """Estimate primer melting temperature using the Wallace rule."""
    sequence = validate_primer(primer, min_length=1, max_length=10**6)
    return 2 * (sequence.count("A") + sequence.count("T")) + 4 * (
        sequence.count("G") + sequence.count("C")
    )


def analyze_primer(primer: str | Seq) -> dict[str, str | int | float | bool]:
    """Return basic quality and sequence metrics for a DNA primer."""
    sequence = validate_primer(primer)
    gc_content = calculate_primer_gc_content(sequence)
    melting_temperature = calculate_primer_tm(sequence)

    return {
        "sequence": sequence,
        "length": len(sequence),
        "gc_content": gc_content,
        "melting_temperature": melting_temperature,
        "valid": True,
    }


def calculate_primer_pair_metrics(
    forward_primer: str | Seq,
    reverse_primer: str | Seq,
) -> dict[str, str | int | float | bool]:
    """Evaluate GC balance, Tm compatibility, and 3-prime complementarity."""
    forward = validate_primer(forward_primer)
    reverse = validate_primer(reverse_primer)

    forward_gc = calculate_primer_gc_content(forward)
    reverse_gc = calculate_primer_gc_content(reverse)
    forward_tm = calculate_primer_tm(forward)
    reverse_tm = calculate_primer_tm(reverse)

    reverse_complement = str(Seq(reverse).reverse_complement())
    forward_reverse_complement = str(Seq(forward).reverse_complement())

    longest_forward_match = max(
        (
            length
            for length in range(1, len(forward) + 1)
            if forward[-length:] in reverse_complement
        ),
        default=0,
    )

    longest_reverse_match = max(
        (
            length
            for length in range(1, len(reverse) + 1)
            if reverse[-length:] in forward_reverse_complement
        ),
        default=0,
    )

    longest_match = max(longest_forward_match, longest_reverse_match)

    gc_difference = abs(forward_gc - reverse_gc)
    tm_difference = abs(forward_tm - reverse_tm)

    return {
        "forward_gc_content": forward_gc,
        "reverse_gc_content": reverse_gc,
        "gc_content_difference": gc_difference,
        "forward_tm": forward_tm,
        "reverse_tm": reverse_tm,
        "tm_difference": tm_difference,
        "three_prime_complementarity": longest_match,
        "compatible": gc_difference <= 10 and tm_difference <= 5 and longest_match < 5,
    }


def design_primers(
    template: str | Seq,
    min_length: int = 18,
    max_length: int = 25,
    min_gc: float = 40.0,
    max_gc: float = 60.0,
    min_tm: float = 50.0,
    max_tm: float = 65.0,
    min_amplicon_size: int = 100,
    max_amplicon_size: int = 1000,
    max_results: int = 10,
) -> list[dict[str, str | int | float | bool]]:
    """Design compatible forward and reverse primer pairs for a DNA template."""
    if not isinstance(template, (str, Seq)):
        raise TypeError("Template must be a string or Bio.Seq.Seq object.")

    sequence = str(template).strip().upper()

    if not sequence:
        raise ValueError("Template cannot be empty.")

    if set(sequence) - set("ATGC"):
        raise ValueError("Template must contain only unambiguous DNA bases.")

    if min_length < 1 or max_length < min_length:
        raise ValueError("Invalid primer length limits.")

    if not 0 <= min_gc <= max_gc <= 100:
        raise ValueError("GC limits must satisfy 0 <= min_gc <= max_gc <= 100.")

    if min_tm < 0 or max_tm < min_tm:
        raise ValueError("Invalid melting-temperature limits.")

    if min_amplicon_size < 1 or max_amplicon_size < min_amplicon_size:
        raise ValueError("Invalid amplicon size limits.")

    if max_results < 1:
        raise ValueError("max_results must be at least 1.")

    forward_candidates = []
    reverse_candidates = []

    for length in range(min_length, max_length + 1):
        for start in range(len(sequence) - length + 1):
            end = start + length
            binding_site = sequence[start:end]
            primer = binding_site
            gc = calculate_primer_gc_content(primer)
            tm = calculate_primer_tm(primer)

            if min_gc <= gc <= max_gc and min_tm <= tm <= max_tm:
                forward_candidates.append((primer, start, end, gc, tm))

            reverse_primer = str(Seq(binding_site).reverse_complement())
            reverse_candidates.append((reverse_primer, start, end, gc, tm))

    results: list[dict[str, str | int | float | bool]] = []

    for (
        forward,
        forward_start,
        forward_end,
        forward_gc,
        forward_tm,
    ) in forward_candidates:
        for (
            reverse,
            reverse_start,
            reverse_end,
            reverse_gc,
            reverse_tm,
        ) in reverse_candidates:
            if reverse_start < forward_end:
                continue

            amplicon_size = reverse_end - forward_start

            if not min_amplicon_size <= amplicon_size <= max_amplicon_size:
                continue

            if not min_gc <= reverse_gc <= max_gc:
                continue

            if not min_tm <= reverse_tm <= max_tm:
                continue

            metrics = calculate_primer_pair_metrics(forward, reverse)

            if not metrics["compatible"]:
                continue

            results.append(
                {
                    "forward_primer": forward,
                    "reverse_primer": reverse,
                    "forward_start": forward_start + 1,
                    "forward_end": forward_end,
                    "reverse_start": reverse_start + 1,
                    "reverse_end": reverse_end,
                    "amplicon_size": amplicon_size,
                    "forward_gc_content": forward_gc,
                    "reverse_gc_content": reverse_gc,
                    "forward_tm": forward_tm,
                    "reverse_tm": reverse_tm,
                    "tm_difference": metrics["tm_difference"],
                    "three_prime_complementarity": (
                        metrics["three_prime_complementarity"]
                    ),
                    "compatible": True,
                }
            )

    results.sort(
        key=lambda result: (
            result["tm_difference"],
            result["three_prime_complementarity"],
            result["amplicon_size"],
        )
    )

    return results[:max_results]
