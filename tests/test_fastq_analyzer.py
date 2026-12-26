import pytest
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from bio_toolkit.fastq_analyzer import (
    analyze_fastq,
    filter_fastq,
    summarize_quality,
)


def create_fastq(path, reads):
    records = []

    for name, sequence, qualities in reads:
        record = SeqRecord(Seq(sequence), id=name, description="")
        record.letter_annotations["phred_quality"] = qualities
        records.append(record)

    SeqIO.write(records, path, "fastq")
    return path


def test_analyze_fastq_returns_read_metrics(tmp_path):
    path = create_fastq(
        tmp_path / "reads.fastq",
        [("read1", "ACGT", [30, 30, 30, 30])],
    )

    result = analyze_fastq(path)

    assert result == [
        {
            "sequence_id": "read1",
            "length": 4,
            "GC_content": 50.0,
            "average_quality": 30.0,
            "minimum_quality": 30,
            "maximum_quality": 30,
        }
    ]


def test_analyze_fastq_handles_multiple_reads(tmp_path):
    path = create_fastq(
        tmp_path / "reads.fastq",
        [
            ("read1", "GGCC", [30, 30, 30, 30]),
            ("read2", "ATAT", [20, 20, 20, 20]),
        ],
    )

    results = analyze_fastq(path)

    assert len(results) == 2
    assert results[0]["GC_content"] == 100.0
    assert results[1]["GC_content"] == 0.0


def test_analyze_fastq_uses_average_quality(tmp_path):
    path = create_fastq(
        tmp_path / "reads.fastq",
        [("read1", "ACGT", [10, 20, 30, 40])],
    )

    result = analyze_fastq(path)[0]

    assert result["average_quality"] == 25.0
    assert result["minimum_quality"] == 10
    assert result["maximum_quality"] == 40


def test_analyze_fastq_handles_lowercase_sequences(tmp_path):
    path = create_fastq(
        tmp_path / "reads.fastq",
        [("read1", "acgt", [30, 30, 30, 30])],
    )

    assert analyze_fastq(path)[0]["GC_content"] == 50.0


def test_analyze_fastq_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        analyze_fastq(tmp_path / "missing.fastq")


def test_analyze_fastq_rejects_empty_file(tmp_path):
    path = tmp_path / "empty.fastq"
    path.write_text("")

    with pytest.raises(ValueError, match="No FASTQ reads"):
        analyze_fastq(path)


def test_summarize_quality_returns_dataset_metrics(tmp_path):
    path = create_fastq(
        tmp_path / "reads.fastq",
        [
            ("read1", "GGCC", [30, 30, 30, 30]),
            ("read2", "ATATAT", [20, 20, 20, 20, 20, 20]),
        ],
    )

    summary = summarize_quality(analyze_fastq(path))

    assert summary == {
        "read_count": 2,
        "total_bases": 10,
        "mean_read_length": 5.0,
        "minimum_read_length": 4,
        "maximum_read_length": 6,
        "mean_GC_content": 50.0,
        "mean_quality": 25.0,
        "minimum_read_quality": 20.0,
        "maximum_read_quality": 30.0,
    }


def test_summarize_quality_rejects_non_list():
    with pytest.raises(TypeError):
        summarize_quality(())


def test_summarize_quality_rejects_empty_list():
    with pytest.raises(ValueError, match="cannot be empty"):
        summarize_quality([])


def test_summarize_quality_rejects_non_dictionary_entry():
    with pytest.raises(TypeError):
        summarize_quality([None])


def test_summarize_quality_rejects_missing_fields():
    with pytest.raises(ValueError, match="missing fields"):
        summarize_quality([{"length": 4}])


@pytest.mark.parametrize(
    "field,value",
    [
        ("length", True),
        ("GC_content", float("nan")),
        ("average_quality", float("inf")),
        ("minimum_quality", "30"),
    ],
)
def test_summarize_quality_rejects_invalid_numeric_fields(field, value):
    read = {
        "length": 4,
        "GC_content": 50.0,
        "average_quality": 30.0,
        "minimum_quality": 30,
        "maximum_quality": 30,
    }
    read[field] = value

    with pytest.raises(ValueError):
        summarize_quality([read])


@pytest.mark.parametrize(
    "field,value",
    [
        ("length", 0),
        ("GC_content", 101),
        ("GC_content", -1),
        ("average_quality", -1),
    ],
)
def test_summarize_quality_rejects_out_of_range_values(field, value):
    read = {
        "length": 4,
        "GC_content": 50.0,
        "average_quality": 30.0,
        "minimum_quality": 30,
        "maximum_quality": 30,
    }
    read[field] = value

    with pytest.raises(ValueError):
        summarize_quality([read])


def test_filter_fastq_retains_passing_reads(tmp_path):
    source = create_fastq(
        tmp_path / "input.fastq",
        [
            ("good", "ACGT", [30, 30, 30, 30]),
            ("poor", "ACGT", [10, 10, 10, 10]),
            ("short", "AC", [30, 30]),
        ],
    )
    destination = tmp_path / "filtered.fastq"

    result = filter_fastq(source, destination, min_average_quality=20, min_length=4)

    assert result["total_reads"] == 3
    assert result["retained_reads"] == 1
    assert result["rejected_reads"] == 2
    assert result["retention_percentage"] == pytest.approx(33.33)

    retained = list(SeqIO.parse(destination, "fastq"))
    assert [record.id for record in retained] == ["good"]


def test_filter_fastq_preserves_quality_scores(tmp_path):
    source = create_fastq(
        tmp_path / "input.fastq",
        [("good", "ACGT", [25, 30, 35, 40])],
    )
    destination = tmp_path / "filtered.fastq"

    filter_fastq(source, destination, min_average_quality=20)

    retained = list(SeqIO.parse(destination, "fastq"))

    assert retained[0].letter_annotations["phred_quality"] == [25, 30, 35, 40]


def test_filter_fastq_rejects_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        filter_fastq(tmp_path / "missing.fastq", tmp_path / "out.fastq")


def test_filter_fastq_rejects_same_input_and_output(tmp_path):
    source = create_fastq(
        tmp_path / "input.fastq",
        [("read1", "ACGT", [30, 30, 30, 30])],
    )

    with pytest.raises(ValueError, match="different"):
        filter_fastq(source, source)


@pytest.mark.parametrize(
    "quality,length,error",
    [
        (-1, 0, ValueError),
        (float("inf"), 0, ValueError),
        (True, 0, ValueError),
        ("20", 0, ValueError),
        (20, -1, ValueError),
        (20, 1.5, TypeError),
        (20, True, TypeError),
    ],
)
def test_filter_fastq_rejects_invalid_thresholds(tmp_path, quality, length, error):
    source = create_fastq(
        tmp_path / "input.fastq",
        [("read1", "ACGT", [30, 30, 30, 30])],
    )

    with pytest.raises(error):
        filter_fastq(
            source,
            tmp_path / "out.fastq",
            min_average_quality=quality,
            min_length=length,
        )


def test_filter_fastq_rejects_empty_input(tmp_path):
    source = tmp_path / "empty.fastq"
    source.write_text("")

    with pytest.raises(ValueError, match="No FASTQ reads"):
        filter_fastq(source, tmp_path / "out.fastq")


def test_filter_fastq_can_retain_no_reads(tmp_path):
    source = create_fastq(
        tmp_path / "input.fastq",
        [("poor", "ACGT", [10, 10, 10, 10])],
    )
    destination = tmp_path / "filtered.fastq"

    result = filter_fastq(source, destination, min_average_quality=30)

    assert result["retained_reads"] == 0
    assert result["rejected_reads"] == 1
    assert list(SeqIO.parse(destination, "fastq")) == []


def test_filter_fastq_retains_reads_at_exact_threshold(tmp_path):
    source = create_fastq(
        tmp_path / "input.fastq",
        [("read1", "ACGT", [20, 20, 20, 20])],
    )

    result = filter_fastq(
        source,
        tmp_path / "filtered.fastq",
        min_average_quality=20,
        min_length=4,
    )

    assert result["retained_reads"] == 1


def test_analyze_record_rejects_missing_quality_scores():
    from types import SimpleNamespace

    from bio_toolkit.fastq_analyzer import _analyze_record

    record = SimpleNamespace(
        id="read1",
        seq="ACGT",
        letter_annotations={},
    )

    with pytest.raises(ValueError, match="no quality scores"):
        _analyze_record(record)


def test_analyze_record_rejects_inconsistent_quality_data():
    from types import SimpleNamespace

    from bio_toolkit.fastq_analyzer import _analyze_record

    record = SimpleNamespace(
        id="read1",
        seq="ACGT",
        letter_annotations={"phred_quality": [30, 30]},
    )

    with pytest.raises(ValueError, match="inconsistent quality"):
        _analyze_record(record)


def test_analyze_record_rejects_empty_sequence():
    from types import SimpleNamespace

    from bio_toolkit.fastq_analyzer import _analyze_record

    record = SimpleNamespace(
        id="read1",
        seq="",
        letter_annotations={"phred_quality": [30]},
    )

    with pytest.raises(ValueError, match="empty sequence"):
        _analyze_record(record)


def test_analyze_fastq_wraps_invalid_record_error(tmp_path, monkeypatch):
    import bio_toolkit.fastq_analyzer as analyzer

    source = create_fastq(
        tmp_path / "input.fastq",
        [("read1", "ACGT", [30, 30, 30, 30])],
    )

    monkeypatch.setattr(
        analyzer,
        "_analyze_record",
        lambda record: (_ for _ in ()).throw(ValueError("invalid record")),
    )

    with pytest.raises(ValueError, match="Invalid FASTQ data"):
        analyzer.analyze_fastq(source)


def test_filter_fastq_cleans_output_after_invalid_record(tmp_path, monkeypatch):
    import bio_toolkit.fastq_analyzer as analyzer

    source = create_fastq(
        tmp_path / "input.fastq",
        [("read1", "ACGT", [30, 30, 30, 30])],
    )
    destination = tmp_path / "filtered.fastq"

    monkeypatch.setattr(
        analyzer,
        "_analyze_record",
        lambda record: (_ for _ in ()).throw(ValueError("invalid record")),
    )

    with pytest.raises(ValueError, match="Invalid FASTQ data"):
        analyzer.filter_fastq(source, destination)

    assert not destination.exists()


def test_filter_fastq_cleans_output_after_os_error(tmp_path, monkeypatch):
    import bio_toolkit.fastq_analyzer as analyzer

    source = create_fastq(
        tmp_path / "input.fastq",
        [("read1", "ACGT", [30, 30, 30, 30])],
    )
    destination = tmp_path / "filtered.fastq"

    def fail_write(*args, **kwargs):
        raise OSError("simulated write failure")

    monkeypatch.setattr(analyzer.SeqIO, "write", fail_write)

    with pytest.raises(OSError, match="simulated write failure"):
        analyzer.filter_fastq(source, destination)

    assert not destination.exists()
