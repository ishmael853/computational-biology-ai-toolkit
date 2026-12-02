def calculate_gc_content_reference(sequence):
    """
    Trusted reference implementation for DNA GC-content calculation.

    Policy:
    - Accept only A, T, G and C.
    - Accept lowercase input by converting it to uppercase.
    - Reject empty sequences.
    - Calculate GC percentage using the total sequence length.
    """

    sequence = str(sequence).upper().strip()

    if not sequence:
        raise ValueError("DNA sequence cannot be empty.")

    valid_nucleotides = set("ATGC")
    invalid = set(sequence) - valid_nucleotides

    if invalid:
        raise ValueError(
            f"Invalid DNA characters: {', '.join(sorted(invalid))}"
        )

    gc_count = sequence.count("G") + sequence.count("C")

    return (gc_count / len(sequence)) * 100
