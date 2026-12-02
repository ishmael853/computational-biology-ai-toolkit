from pathlib import Path

from src.bio_toolkit.data_processor import process_fasta, generate_summary, save_report

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "sample_sequences.fasta"


def test_process_fasta():
    dataframe = process_fasta(DATA_FILE)

    assert len(dataframe) == 4
    assert "GC_content" in dataframe.columns
    assert "sequence_id" in dataframe.columns


def test_generate_summary():
    dataframe = process_fasta(DATA_FILE)

    summary = generate_summary(dataframe)

    assert summary["total_sequences"] == 4
    assert summary["average_length"] > 0
    assert 0 <= summary["average_gc_content"] <= 100


def test_save_report(tmp_path):
    dataframe = process_fasta(DATA_FILE)

    output_file = tmp_path / "analysis_report.csv"

    save_report(dataframe, output_file)

    assert output_file.exists()
