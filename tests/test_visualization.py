from pathlib import Path

import pytest

from src.bio_toolkit.data_processor import process_fasta
from src.bio_toolkit.visualization import (
    plot_gc_content,
    plot_nucleotide_composition,
    plot_sequence_lengths,
    validate_dataframe,
)

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "sample_sequences.fasta"


@pytest.fixture
def dataframe():
    return process_fasta(DATA_FILE)


def test_gc_content_plot(dataframe, tmp_path):
    output = tmp_path / "gc_content.png"

    plot_gc_content(dataframe, output)

    assert output.exists()
    assert output.stat().st_size > 0


def test_nucleotide_plot(dataframe, tmp_path):
    output = tmp_path / "nucleotide_composition.png"

    plot_nucleotide_composition(dataframe, output)

    assert output.exists()
    assert output.stat().st_size > 0


def test_sequence_length_plot(dataframe, tmp_path):
    output = tmp_path / "sequence_lengths.png"

    plot_sequence_lengths(dataframe, output)

    assert output.exists()
    assert output.stat().st_size > 0


def test_empty_dataframe():
    import pandas as pd

    with pytest.raises(ValueError):
        validate_dataframe(pd.DataFrame())


def test_missing_columns():
    import pandas as pd

    dataframe = pd.DataFrame({"sequence_id": ["seq1"], "length": [10]})

    with pytest.raises(ValueError):
        validate_dataframe(dataframe)
