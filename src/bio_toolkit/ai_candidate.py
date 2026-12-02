def calculate_gc_content(sequence):
    """
    Simulated AI-generated candidate.

    This implementation intentionally contains scientific
    and validation errors for evaluator testing.
    """

    sequence = str(sequence).upper().strip()

    # Intentional bug: cytosine (C) is not counted.
    gc_count = sequence.count("G")

    return (gc_count / len(sequence)) * 100
