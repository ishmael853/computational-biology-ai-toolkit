from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REQUIRED_COLUMNS = {"sequence_id", "length", "A", "T", "G", "C", "GC_content"}


def validate_dataframe(dataframe):
    """Validate the biological analysis dataset."""

    missing = REQUIRED_COLUMNS - set(dataframe.columns)

    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    if dataframe.empty:
        raise ValueError("Cannot visualize an empty dataset.")


def plot_gc_content(dataframe, output_path):
    """Create a GC-content chart for individual DNA sequences."""

    validate_dataframe(dataframe)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(dataframe["sequence_id"], dataframe["GC_content"])

    ax.set_title("GC Content by DNA Sequence")
    ax.set_xlabel("Sequence")
    ax.set_ylabel("GC Content (%)")
    ax.set_ylim(0, 100)

    plt.xticks(rotation=30)
    fig.tight_layout()

    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    return output_path


def plot_nucleotide_composition(dataframe, output_path):
    """Visualize nucleotide counts for each sequence."""

    validate_dataframe(dataframe)

    columns = ["A", "T", "G", "C"]

    ax = dataframe.set_index("sequence_id")[columns].plot(kind="bar", figsize=(10, 5))

    ax.set_title("Nucleotide Composition")
    ax.set_xlabel("Sequence")
    ax.set_ylabel("Nucleotide Count")

    fig = ax.get_figure()
    fig.tight_layout()

    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    return output_path


def plot_sequence_lengths(dataframe, output_path):
    """Create a histogram of DNA sequence lengths."""

    validate_dataframe(dataframe)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(dataframe["length"], bins="auto")

    ax.set_title("DNA Sequence Length Distribution")
    ax.set_xlabel("Sequence Length (nucleotides)")
    ax.set_ylabel("Frequency")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    return output_path
