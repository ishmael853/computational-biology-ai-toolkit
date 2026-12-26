from math import isfinite
from pathlib import Path

from Bio import SeqIO


def _validate_thresholds(min_average_quality, min_length):
    """Validate FASTQ filtering thresholds."""
    if (
        isinstance(min_average_quality, bool)
        or not isinstance(min_average_quality, (int, float))
        or not isfinite(min_average_quality)
        or min_average_quality < 0
    ):
        raise ValueError("min_average_quality must be a finite non-negative number.")

    if isinstance(min_length, bool) or not isinstance(min_length, int):
        raise TypeError("min_length must be an integer.")

    if min_length < 0:
        raise ValueError("min_length cannot be negative.")


def _analyze_record(record):
    """Calculate sequence and Phred quality metrics for one FASTQ read."""
    sequence = str(record.seq).upper()

    if not sequence:
        raise ValueError(f"Read {record.id!r} has an empty sequence.")

    qualities = record.letter_annotations.get("phred_quality")

    if not qualities:
        raise ValueError(f"Read {record.id!r} has no quality scores.")

    if len(sequence) != len(qualities):
        raise ValueError(f"Read {record.id!r} has inconsistent quality data.")

    average_quality = sum(qualities) / len(qualities)
    gc_count = sequence.count("G") + sequence.count("C")

    return {
        "sequence_id": record.id,
        "length": len(sequence),
        "GC_content": round(gc_count / len(sequence) * 100, 2),
        "average_quality": round(average_quality, 2),
        "minimum_quality": min(qualities),
        "maximum_quality": max(qualities),
    }


def analyze_fastq(file_path):
    """Analyze sequence length, GC content and quality for every FASTQ read."""
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"FASTQ file not found: {path}")

    results = []

    try:
        for record in SeqIO.parse(path, "fastq"):
            results.append(_analyze_record(record))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid FASTQ data in {path}: {exc}") from exc

    if not results:
        raise ValueError("No FASTQ reads found.")

    return results


def summarize_quality(reads):
    """Summarize quality and sequence metrics across analyzed FASTQ reads."""
    if not isinstance(reads, list):
        raise TypeError("reads must be a list of read-analysis dictionaries.")

    if not reads:
        raise ValueError("reads cannot be empty.")

    required_fields = (
        "length",
        "GC_content",
        "average_quality",
        "minimum_quality",
        "maximum_quality",
    )

    for index, read in enumerate(reads):
        if not isinstance(read, dict):
            raise TypeError(f"Read at index {index} must be a dictionary.")

        missing = [field for field in required_fields if field not in read]

        if missing:
            raise ValueError(
                f"Read at index {index} is missing fields: {', '.join(missing)}"
            )

        for field in required_fields:
            value = read[field]

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
            ):
                raise ValueError(f"Read field {field!r} must be finite and numeric.")

        if read["length"] <= 0:
            raise ValueError("Read lengths must be positive.")

        if not 0 <= read["GC_content"] <= 100:
            raise ValueError("GC content must be between 0 and 100.")

        if read["average_quality"] < 0:
            raise ValueError("Average quality cannot be negative.")

    lengths = [read["length"] for read in reads]
    gc_values = [read["GC_content"] for read in reads]
    quality_values = [read["average_quality"] for read in reads]

    return {
        "read_count": len(reads),
        "total_bases": sum(lengths),
        "mean_read_length": round(sum(lengths) / len(lengths), 2),
        "minimum_read_length": min(lengths),
        "maximum_read_length": max(lengths),
        "mean_GC_content": round(sum(gc_values) / len(gc_values), 2),
        "mean_quality": round(sum(quality_values) / len(quality_values), 2),
        "minimum_read_quality": min(quality_values),
        "maximum_read_quality": max(quality_values),
    }


def filter_fastq(
    input_path,
    output_path,
    min_average_quality=20,
    min_length=0,
):
    """Write reads meeting quality and length thresholds to a new FASTQ file."""
    _validate_thresholds(min_average_quality, min_length)

    source = Path(input_path)
    destination = Path(output_path)

    if not source.is_file():
        raise FileNotFoundError(f"FASTQ file not found: {source}")

    if source.resolve() == destination.resolve():
        raise ValueError("Input and output paths must be different.")

    total_reads = 0
    retained_reads = 0

    try:
        with destination.open("w", encoding="utf-8", newline="\n") as output:
            for record in SeqIO.parse(source, "fastq"):
                total_reads += 1
                metrics = _analyze_record(record)

                if (
                    metrics["average_quality"] >= min_average_quality
                    and metrics["length"] >= min_length
                ):
                    SeqIO.write(record, output, "fastq")
                    retained_reads += 1
    except (ValueError, TypeError) as exc:
        destination.unlink(missing_ok=True)
        raise ValueError(f"Invalid FASTQ data in {source}: {exc}") from exc
    except OSError:
        destination.unlink(missing_ok=True)
        raise

    if total_reads == 0:
        destination.unlink(missing_ok=True)
        raise ValueError("No FASTQ reads found.")

    return {
        "total_reads": total_reads,
        "retained_reads": retained_reads,
        "rejected_reads": total_reads - retained_reads,
        "retention_percentage": round(retained_reads / total_reads * 100, 2),
        "minimum_average_quality": min_average_quality,
        "minimum_length": min_length,
        "output_path": str(destination),
    }
