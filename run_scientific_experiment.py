from pathlib import Path

from src.bio_toolkit.data_processor import (
    process_fasta,
    generate_summary
)

from src.bio_toolkit.statistics import compare_groups

from src.bio_toolkit.reporting import (
    create_experiment_report,
    save_experiment_report
)


BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "sample_sequences.fasta"

OUTPUT_FILE = (
    BASE_DIR / "outputs" / "scientific_experiment_report.json"
)

RANDOM_SEED = 42
BOOTSTRAP_SAMPLES = 2000


def main():
    """Execute a reproducible computational biology experiment."""

    print("Starting scientific experiment...")

    # Step 1: Analyze DNA sequences.
    dataframe = process_fasta(DATA_FILE)

    sequence_summary = generate_summary(dataframe)

    # Step 2: Define synthetic numerical observations.
    # These are demonstration values, not experimental biological data.
    group_a = [12, 14, 13, 15, 11, 14, 13, 12]
    group_b = [20, 22, 21, 24, 19, 23, 22, 21]

    # Step 3: Perform statistical analysis.
    statistical_results = compare_groups(
        group_a,
        group_b,
        method="mann_whitney",
        bootstrap_samples=BOOTSTRAP_SAMPLES,
        random_state=RANDOM_SEED
    )

    # Step 4: Record experiment configuration.
    configuration = {
        "statistical_method": "mann_whitney",
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "random_seed": RANDOM_SEED,
        "input_format": "FASTA",
        "sequence_type": "DNA",
        "gc_content_policy": (
            "Expected GC contribution for IUPAC ambiguity codes, "
            "assuming equal probability among represented nucleotides."
        ),
        "statistical_data": (
            "Synthetic numerical observations for demonstration only."
        )
    }

    # Step 5: Build the scientific report.
    report = create_experiment_report(
        experiment_name="Computational Biology Reproducibility Experiment",
        configuration=configuration,
        sequence_summary=sequence_summary,
        statistical_results=statistical_results,
        input_file=DATA_FILE
    )

    # Step 6: Save the report.
    saved_path = save_experiment_report(
        report,
        OUTPUT_FILE
    )

    print("\nExperiment completed successfully.")

    print(f"Sequences analyzed: {sequence_summary['total_sequences']}")

    print(
        "Average GC content: "
        f"{sequence_summary['average_gc_content']}%"
    )

    print(
        "Statistical method: "
        f"{statistical_results['test']}"
    )

    print(
        "P-value: "
        f"{statistical_results['p_value']:.6f}"
    )

    print(
        "Effect size: "
        f"{statistical_results['effect_size']:.4f}"
    )

    print(f"\nScientific report saved to: {saved_path}")


if __name__ == "__main__":
    main()
