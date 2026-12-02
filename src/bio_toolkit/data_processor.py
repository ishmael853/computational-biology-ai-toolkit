import pandas as pd

from src.bio_toolkit.sequence_analyzer import analyze_fasta


def process_fasta(file_path):
    """
    Convert analyzed FASTA sequences into a Pandas DataFrame.
    """

    results = analyze_fasta(file_path)

    dataframe = pd.DataFrame(results)

    return dataframe


def generate_summary(dataframe):
    """
    Generate descriptive statistics for the analyzed sequences.
    """

    summary = {
        "total_sequences": len(dataframe),
        "average_length": round(dataframe["length"].mean(), 2),
        "average_gc_content": round(dataframe["GC_content"].mean(), 2),
        "maximum_length": int(dataframe["length"].max()),
        "minimum_length": int(dataframe["length"].min()),
    }

    return summary


def save_report(dataframe, output_path):
    """
    Save sequence analysis results as a CSV report.
    """

    dataframe.to_csv(output_path, index=False)

    return output_path
