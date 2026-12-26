from pathlib import Path
from types import SimpleNamespace

import pytest

from bio_toolkit.protein_domain_analyzer import (
    analyze_protein_domains,
    analyze_protein_domains_domtblout,
    analyze_protein_domains_fasta,
)


def _domtblout_row(
    domain_id="PF00001",
    accession="PF00001.1",
    domain_length=100,
    sequence_id="protein001",
    protein_length=200,
    evalue="1e-18",
    hmm_start=5,
    hmm_end=50,
    query_start=20,
    query_end=65,
    description="Protein domain",
):
    fields = [
        domain_id,
        accession,
        str(domain_length),
        sequence_id,
        "-",
        str(protein_length),
        "1e-20",
        "80.0",
        "0.1",
        "1",
        "1",
        "1e-18",
        evalue,
        "75.0",
        "0.0",
        str(hmm_start),
        str(hmm_end),
        str(query_start),
        str(query_end),
        str(query_start - 2),
        str(query_end + 2),
        "0.95",
        description,
    ]
    return " ".join(fields)


def _write_domtblout(tmp_path: Path, *rows: str) -> Path:
    path = tmp_path / "domains.domtblout"
    path.write_text(
        "# HMMER3/f [synthetic test fixture]\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    return path


def _make_query_result(
    *,
    sequence_id="protein001",
    protein_length=200,
    hits=None,
):
    return (
        SimpleNamespace(
            id=sequence_id,
            seq_len=protein_length,
            __iter__=None,
        )
        if hits is None
        else _QueryResult(
            sequence_id,
            protein_length,
            hits,
        )
    )


class _QueryResult:
    def __init__(self, sequence_id, protein_length, hits):
        self.id = sequence_id
        self.seq_len = protein_length
        self.hits = hits

    def __iter__(self):
        return iter(self.hits)


def _make_hit(
    *,
    domain_id="PF00001",
    accession="PF00001.1",
    description="Protein domain",
    domain_length=100,
    evalue=1e-18,
    conditional_evalue=1e-16,
    bitscore=75.0,
    query_start=19,
    query_end=65,
    hmm_start=4,
    hmm_end=50,
    domain_index=1,
):
    hsp = SimpleNamespace(
        evalue=evalue,
        evalue_cond=conditional_evalue,
        bitscore=bitscore,
        query_start=query_start,
        query_end=query_end,
        hit_start=hmm_start,
        hit_end=hmm_end,
        domain_index=domain_index,
    )
    return SimpleNamespace(
        id=domain_id,
        accession=accession,
        description=description,
        seq_len=domain_length,
        hsps=[hsp],
    )


def test_analyze_protein_domains_returns_expected_annotation():
    result = analyze_protein_domains(
        _make_query_result(
            hits=[
                _make_hit(),
            ]
        )
    )

    assert result == {
        "sequence_id": "protein001",
        "protein_length": 200,
        "domain_count": 1,
        "domains": [
            {
                "domain_id": "PF00001",
                "domain_accession": "PF00001.1",
                "description": "Protein domain",
                "domain_index": 1,
                "start": 20,
                "end": 65,
                "hmm_start": 5,
                "hmm_end": 50,
                "domain_length": 100,
                "protein_length": 200,
                "evalue": 1e-18,
                "conditional_evalue": 1e-16,
                "bitscore": 75.0,
                "sequence_coverage": 23.0,
                "domain_coverage": 46.0,
                "overlaps": False,
            }
        ],
    }


def test_analyze_protein_domains_accepts_empty_query_result():
    result = analyze_protein_domains(_make_query_result(hits=[]))

    assert result == {
        "sequence_id": "protein001",
        "protein_length": 200,
        "domain_count": 0,
        "domains": [],
    }


def test_analyze_protein_domains_sorts_annotations():
    result = analyze_protein_domains(
        _make_query_result(
            hits=[
                _make_hit(
                    domain_id="PF00002",
                    query_start=99,
                    query_end=130,
                    domain_index=2,
                ),
                _make_hit(
                    domain_id="PF00001",
                    query_start=9,
                    query_end=40,
                    domain_index=1,
                ),
            ]
        )
    )

    assert [domain["domain_id"] for domain in result["domains"]] == [
        "PF00001",
        "PF00002",
    ]


def test_analyze_protein_domains_detects_overlapping_annotations():
    result = analyze_protein_domains(
        _make_query_result(
            hits=[
                _make_hit(
                    domain_id="PF00001",
                    query_start=19,
                    query_end=80,
                ),
                _make_hit(
                    domain_id="PF00002",
                    query_start=59,
                    query_end=100,
                ),
            ]
        )
    )

    assert all(domain["overlaps"] for domain in result["domains"])


def test_analyze_protein_domains_does_not_flag_adjacent_domains():
    result = analyze_protein_domains(
        _make_query_result(
            hits=[
                _make_hit(
                    domain_id="PF00001",
                    query_start=0,
                    query_end=49,
                ),
                _make_hit(
                    domain_id="PF00002",
                    query_start=50,
                    query_end=99,
                ),
            ]
        )
    )

    assert not any(domain["overlaps"] for domain in result["domains"])


def test_analyze_protein_domains_filters_by_independent_evalue():
    result = analyze_protein_domains(
        _make_query_result(
            hits=[
                _make_hit(evalue=1e-10),
                _make_hit(
                    domain_id="PF00002",
                    evalue=1e-3,
                ),
            ]
        ),
        evalue_threshold=1e-5,
    )

    assert result["domain_count"] == 1
    assert result["domains"][0]["domain_id"] == "PF00001"


def test_analyze_protein_domains_includes_evalue_at_threshold():
    result = analyze_protein_domains(
        _make_query_result(
            hits=[
                _make_hit(evalue=1e-5),
            ]
        ),
        evalue_threshold=1e-5,
    )

    assert result["domain_count"] == 1


@pytest.mark.parametrize(
    "threshold",
    [-1, float("inf"), float("-inf"), float("nan"), True, "1e-5", None],
)
def test_analyze_protein_domains_rejects_invalid_evalue_threshold(threshold):
    with pytest.raises(ValueError, match="evalue_threshold"):
        analyze_protein_domains(
            _make_query_result(hits=[]),
            evalue_threshold=threshold,
        )


def test_analyze_protein_domains_rejects_missing_sequence_id():
    query_result = _make_query_result(
        sequence_id=" ",
        hits=[],
    )

    with pytest.raises(ValueError, match="sequence ID"):
        analyze_protein_domains(query_result)


@pytest.mark.parametrize(
    "protein_length",
    [0, -1, True, 1.5, None],
)
def test_analyze_protein_domains_rejects_invalid_protein_length(
    protein_length,
):
    query_result = _make_query_result(
        protein_length=protein_length,
        hits=[],
    )

    with pytest.raises(ValueError, match="sequence length"):
        analyze_protein_domains(query_result)


def test_analyze_protein_domains_rejects_invalid_domain_evalue():
    result = _make_query_result(
        hits=[
            _make_hit(evalue=float("nan")),
        ]
    )

    with pytest.raises(ValueError, match="Domain E-value"):
        analyze_protein_domains(result)


def test_analyze_protein_domains_rejects_invalid_conditional_evalue():
    result = _make_query_result(
        hits=[
            _make_hit(conditional_evalue=float("inf")),
        ]
    )

    with pytest.raises(ValueError, match="Domain statistics"):
        analyze_protein_domains(result)


def test_analyze_protein_domains_rejects_invalid_bitscore():
    result = _make_query_result(
        hits=[
            _make_hit(bitscore=float("nan")),
        ]
    )

    with pytest.raises(ValueError, match="Domain statistics"):
        analyze_protein_domains(result)


def test_analyze_protein_domains_rejects_invalid_profile_length():
    with pytest.raises(ValueError, match="HMM profile length"):
        analyze_protein_domains(
            _make_query_result(
                hits=[
                    _make_hit(domain_length=0),
                ]
            )
        )


@pytest.mark.parametrize(
    ("query_start", "query_end"),
    [(-1, 50), (50, 50), (50, 201)],
)
def test_analyze_protein_domains_rejects_invalid_query_coordinates(
    query_start,
    query_end,
):
    with pytest.raises(ValueError, match="protein alignment coordinates"):
        analyze_protein_domains(
            _make_query_result(
                hits=[
                    _make_hit(
                        query_start=query_start,
                        query_end=query_end,
                    )
                ]
            )
        )


@pytest.mark.parametrize(
    ("hmm_start", "hmm_end"),
    [(-1, 50), (50, 50), (50, 101)],
)
def test_analyze_protein_domains_rejects_invalid_hmm_coordinates(
    hmm_start,
    hmm_end,
):
    with pytest.raises(ValueError, match="HMM profile coordinates"):
        analyze_protein_domains(
            _make_query_result(
                hits=[
                    _make_hit(
                        hmm_start=hmm_start,
                        hmm_end=hmm_end,
                    )
                ]
            )
        )


def test_domtblout_parser_reads_real_hmmscan_format(tmp_path):
    path = _write_domtblout(
        tmp_path,
        _domtblout_row(),
    )

    results = analyze_protein_domains_domtblout(path)

    assert len(results) == 1
    assert results[0]["sequence_id"] == "protein001"
    assert results[0]["protein_length"] == 200
    assert results[0]["domain_count"] == 1

    domain = results[0]["domains"][0]
    assert domain["domain_id"] == "PF00001"
    assert domain["domain_accession"] == "PF00001.1"
    assert domain["description"] == "Protein domain"
    assert domain["start"] == 20
    assert domain["end"] == 65
    assert domain["hmm_start"] == 5
    assert domain["hmm_end"] == 50
    assert domain["evalue"] == pytest.approx(1e-18)


def test_domtblout_parser_groups_multiple_proteins(tmp_path):
    path = _write_domtblout(
        tmp_path,
        _domtblout_row(sequence_id="protein001"),
        _domtblout_row(
            sequence_id="protein002",
            domain_id="PF00002",
        ),
    )

    results = analyze_protein_domains_domtblout(path)

    assert [result["sequence_id"] for result in results] == [
        "protein001",
        "protein002",
    ]


def test_domtblout_parser_filters_weak_domain_matches(tmp_path):
    path = _write_domtblout(
        tmp_path,
        _domtblout_row(evalue="1e-20"),
        _domtblout_row(
            domain_id="PF00002",
            evalue="1e-2",
        ),
    )

    results = analyze_protein_domains_domtblout(
        path,
        evalue_threshold=1e-5,
    )

    assert results[0]["domain_count"] == 1


def test_domtblout_parser_returns_empty_results_for_empty_file(tmp_path):
    path = tmp_path / "empty.domtblout"
    path.write_text("# No domain matches\n", encoding="utf-8")

    assert analyze_protein_domains_domtblout(path) == []


def test_domtblout_parser_rejects_missing_file(tmp_path):
    path = tmp_path / "missing.domtblout"

    with pytest.raises(FileNotFoundError, match="HMMER domain table"):
        analyze_protein_domains_domtblout(path)


def test_fasta_analysis_associates_domain_annotations(tmp_path):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(
        ">protein001\n" + "A" * 200 + "\n",
        encoding="utf-8",
    )
    domtblout_path = _write_domtblout(
        tmp_path,
        _domtblout_row(),
    )

    results = analyze_protein_domains_fasta(
        fasta_path,
        domtblout_path,
    )

    assert len(results) == 1
    assert results[0]["sequence_id"] == "protein001"
    assert results[0]["domain_count"] == 1


def test_fasta_analysis_includes_proteins_without_domains(tmp_path):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(
        ">protein001\n" + "A" * 200 + "\n>protein002\n" + "C" * 150 + "\n",
        encoding="utf-8",
    )
    domtblout_path = _write_domtblout(
        tmp_path,
        _domtblout_row(),
    )

    results = analyze_protein_domains_fasta(
        fasta_path,
        domtblout_path,
    )

    assert len(results) == 2
    assert results[1] == {
        "sequence_id": "protein002",
        "protein_length": 150,
        "domain_count": 0,
        "domains": [],
    }


def test_fasta_analysis_rejects_missing_fasta(tmp_path):
    domtblout_path = _write_domtblout(
        tmp_path,
        _domtblout_row(),
    )

    with pytest.raises(FileNotFoundError, match="FASTA"):
        analyze_protein_domains_fasta(
            tmp_path / "missing.fasta",
            domtblout_path,
        )


def test_fasta_analysis_rejects_empty_fasta(tmp_path):
    fasta_path = tmp_path / "empty.fasta"
    fasta_path.write_text("", encoding="utf-8")
    domtblout_path = _write_domtblout(tmp_path)

    with pytest.raises(ValueError, match="contains no sequences"):
        analyze_protein_domains_fasta(
            fasta_path,
            domtblout_path,
        )


def test_fasta_analysis_rejects_duplicate_ids(tmp_path):
    fasta_path = tmp_path / "duplicate.fasta"
    fasta_path.write_text(
        ">protein001\nAAAA\n>protein001\nCCCC\n",
        encoding="utf-8",
    )
    domtblout_path = _write_domtblout(tmp_path)

    with pytest.raises(ValueError, match="Duplicate FASTA"):
        analyze_protein_domains_fasta(
            fasta_path,
            domtblout_path,
        )


def test_fasta_analysis_rejects_empty_sequence(tmp_path):
    fasta_path = tmp_path / "empty_sequence.fasta"
    fasta_path.write_text(
        ">protein001\n",
        encoding="utf-8",
    )
    domtblout_path = _write_domtblout(tmp_path)

    with pytest.raises(ValueError, match="cannot be empty"):
        analyze_protein_domains_fasta(
            fasta_path,
            domtblout_path,
        )


def test_fasta_analysis_rejects_unknown_hmmer_sequence_id(tmp_path):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(
        ">protein001\n" + "A" * 200 + "\n",
        encoding="utf-8",
    )
    domtblout_path = _write_domtblout(
        tmp_path,
        _domtblout_row(sequence_id="unknown_protein"),
    )

    with pytest.raises(ValueError, match="absent from FASTA"):
        analyze_protein_domains_fasta(
            fasta_path,
            domtblout_path,
        )


def test_fasta_analysis_rejects_sequence_length_mismatch(tmp_path):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(
        ">protein001\n" + "A" * 100 + "\n",
        encoding="utf-8",
    )
    domtblout_path = _write_domtblout(
        tmp_path,
        _domtblout_row(protein_length=200),
    )

    with pytest.raises(ValueError, match="Sequence length mismatch"):
        analyze_protein_domains_fasta(
            fasta_path,
            domtblout_path,
        )


def test_fasta_analysis_rejects_malformed_domtblout(tmp_path):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(
        ">protein001\n" + "A" * 200 + "\n",
        encoding="utf-8",
    )
    domtblout_path = tmp_path / "malformed.domtblout"
    domtblout_path.write_text(
        "invalid HMMER record\n",
        encoding="utf-8",
    )

    with pytest.raises((ValueError, IndexError)):
        analyze_protein_domains_fasta(
            fasta_path,
            domtblout_path,
        )


def test_fasta_analysis_rejects_whitespace_only_sequence_id(
    tmp_path,
    monkeypatch,
):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(">placeholder\\nA\\n", encoding="utf-8")
    domtblout_path = _write_domtblout(tmp_path)

    record = SimpleNamespace(id="   ", seq="A")
    monkeypatch.setattr(
        "bio_toolkit.protein_domain_analyzer.SeqIO.parse",
        lambda *_args: iter([record]),
    )

    with pytest.raises(ValueError, match="non-empty sequence IDs"):
        analyze_protein_domains_fasta(fasta_path, domtblout_path)


def test_fasta_analysis_rejects_duplicate_hmmer_sequence_ids(
    tmp_path,
    monkeypatch,
):
    fasta_path = tmp_path / "proteins.fasta"
    fasta_path.write_text(
        ">protein001\n" + "A" * 200 + "\n",
        encoding="utf-8",
    )
    domtblout_path = _write_domtblout(tmp_path)

    annotation = {
        "sequence_id": "protein001",
        "protein_length": 200,
        "domain_count": 0,
        "domains": [],
    }

    monkeypatch.setattr(
        "bio_toolkit.protein_domain_analyzer.analyze_protein_domains_domtblout",
        lambda *_args: [annotation, annotation.copy()],
    )

    with pytest.raises(ValueError, match="Duplicate HMMER query"):
        analyze_protein_domains_fasta(fasta_path, domtblout_path)
