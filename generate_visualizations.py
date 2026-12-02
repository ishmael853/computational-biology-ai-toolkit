from pathlib import Path

from src.bio_toolkit.data_processor import process_fasta

from src.bio_toolkit.visualization import (
    plot_gc_content,
    plot_nucleotide_composition,
    plot_sequence_lengths
)


BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "sample_sequences.fasta"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

dataframe = process_fasta(DATA_FILE)

plot_gc_content(
    dataframe,
    OUTPUT_DIR / "gc_content.png"
)

plot_nucleotide_composition(
    dataframe,
    OUTPUT_DIR / "nucleotide_composition.png"
)

plot_sequence_lengths(
    dataframe,
    OUTPUT_DIR / "sequence_lengths.png"
)

print("Scientific visualizations generated successfully.")

print("\nSequence analysis:")
print(dataframe.to_string(index=False))
