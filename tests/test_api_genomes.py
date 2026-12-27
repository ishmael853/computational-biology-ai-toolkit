import asyncio

import httpx
import pytest

from bio_toolkit.api.app import create_app
from bio_toolkit.api.security import create_access_token, load_auth_settings
from bio_toolkit.api.users import create_user
from bio_toolkit.persistence.config import load_database_settings
from bio_toolkit.persistence.database import (
    create_database_engine,
    create_session_factory,
)
from bio_toolkit.persistence.models import Base


@pytest.fixture
def session_factory():
    engine = create_database_engine(load_database_settings({"APP_ENV": "testing"}))
    Base.metadata.create_all(engine)
    yield create_session_factory(engine)
    engine.dispose()


@pytest.fixture
def genome_api(session_factory, monkeypatch):
    monkeypatch.setenv(
        "JWT_SECRET_KEY",
        "test-secret-key-that-is-at-least-32-bytes",
    )
    settings = load_auth_settings()
    app = create_app(session_factory)

    def account(role="researcher"):
        with session_factory() as session:
            user = create_user(
                session,
                f"{role}@example.com",
                "Strong-Password-123!",
                role=role,
            )
            session.commit()
            return user.id

    def headers(user_id):
        token = create_access_token(user_id, settings)
        return {"Authorization": f"Bearer {token}"}

    def request(method="POST", user_id=None, **kwargs):
        if user_id is not None:
            kwargs.setdefault("headers", {}).update(headers(user_id))

        async def make_request():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                return await client.request(
                    method,
                    "/api/v1/genomes/analyze",
                    **kwargs,
                )

        return asyncio.run(make_request())

    return account, request


def fasta_upload(content):
    return {
        "file": (
            "sample.fasta",
            content.encode("utf-8"),
            "text/plain",
        )
    }


def test_genome_analysis_returns_composition_and_skew(genome_api):
    account, request = genome_api
    response = request(
        user_id=account(),
        files=fasta_upload(">genome_1\nATGCGC\n"),
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["record_count"] == 1

    result = payload["analyses"]["sequence"][0]
    assert result["sequence_id"] == "genome_1"
    assert result["length"] == 6
    assert result["A"] == 1
    assert result["T"] == 1
    assert result["G"] == 2
    assert result["C"] == 2
    assert result["GC_content"] == 66.67
    assert result["AT_content"] == 33.33
    assert result["GC_skew"] == 0
    assert result["AT_skew"] == 0
    assert result["ambiguous_count"] == 0
    assert result["nucleotide_frequencies"] == {
        "A": 16.67,
        "T": 16.67,
        "G": 33.33,
        "C": 33.33,
    }
    assert result["gc_windows"] == []


def test_genome_analysis_supports_multiple_fasta_records(genome_api):
    account, request = genome_api
    response = request(
        user_id=account(),
        files=fasta_upload(">genome_1\nATGC\n>genome_2\nGGCC\n"),
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["record_count"] == 2
    assert [result["sequence_id"] for result in payload["analyses"]["sequence"]] == [
        "genome_1",
        "genome_2",
    ]


def test_genome_analysis_reports_expected_iupac_frequencies(genome_api):
    account, request = genome_api
    response = request(
        user_id=account(),
        files=fasta_upload(">ambiguous\nAR\n"),
    )

    assert response.status_code == 200
    result = response.json()["analyses"]["sequence"][0]
    assert result["A"] == 1.5
    assert result["G"] == 0.5
    assert result["GC_content"] == 25
    assert result["AT_content"] == 75
    assert result["ambiguous_count"] == 1
    assert result["nucleotide_frequencies"] == {
        "A": 75,
        "T": 0,
        "G": 25,
        "C": 0,
    }


def test_genome_analysis_supports_gc_windows(genome_api):
    account, request = genome_api
    response = request(
        user_id=account(),
        files=fasta_upload(">genome_1\nATGCGC\n"),
        data={
            "include_windows": "true",
            "window_size": "4",
            "step_size": "2",
        },
    )

    assert response.status_code == 200
    result = response.json()["analyses"]["sequence"][0]
    assert result["gc_windows"] == [
        {"start": 1, "end": 4, "length": 4, "GC_content": 50},
        {"start": 3, "end": 6, "length": 4, "GC_content": 100},
    ]


def test_genome_analysis_defaults_window_step_to_window_size(genome_api):
    account, request = genome_api
    response = request(
        user_id=account(),
        files=fasta_upload(">genome_1\nATGCGC\n"),
        data={
            "include_windows": "true",
            "window_size": "3",
        },
    )

    assert response.status_code == 200
    result = response.json()["analyses"]["sequence"][0]
    assert result["gc_windows"] == [
        {"start": 1, "end": 3, "length": 3, "GC_content": 33.33},
        {"start": 4, "end": 6, "length": 3, "GC_content": 100},
    ]


def test_genome_analysis_requires_authentication(genome_api):
    _, request = genome_api
    response = request(files=fasta_upload(">genome_1\nATGC\n"))
    assert response.status_code == 401


def test_genome_analysis_rejects_viewer_role(genome_api):
    account, request = genome_api
    response = request(
        user_id=account("viewer"),
        files=fasta_upload(">genome_1\nATGC\n"),
    )
    assert response.status_code == 403


@pytest.mark.parametrize(
    ("content", "detail"),
    [
        ("", "empty"),
        (">genome_1\n", "identifier and sequence"),
        (">genome_1\nATGX\n", "Genome analysis failed"),
        ("ATGC\n", "could not be parsed as FASTA"),
    ],
)
def test_genome_analysis_rejects_invalid_fasta(genome_api, content, detail):
    account, request = genome_api
    response = request(
        user_id=account(),
        files=fasta_upload(content),
    )

    assert response.status_code == 422
    assert detail.lower() in response.json()["detail"].lower()


def test_genome_analysis_rejects_duplicate_identifiers(genome_api):
    account, request = genome_api
    response = request(
        user_id=account(),
        files=fasta_upload(">genome_1\nATGC\n>genome_1\nGGCC\n"),
    )

    assert response.status_code == 422
    assert "unique" in response.json()["detail"].lower()


def test_genome_analysis_rejects_oversized_upload(genome_api):
    account, request = genome_api
    content = ">genome_1\n" + ("A" * (1024 * 1024))
    response = request(
        user_id=account(),
        files=fasta_upload(content),
    )

    assert response.status_code == 413


def test_genome_analysis_rejects_too_many_records(genome_api):
    account, request = genome_api
    content = "".join(f">genome_{i}\nATGC\n" for i in range(51))
    response = request(
        user_id=account(),
        files=fasta_upload(content),
    )

    assert response.status_code == 422
    assert "50" in response.json()["detail"]


def test_genome_analysis_rejects_overlong_sequence(genome_api):
    account, request = genome_api
    content = ">genome_1\n" + ("A" * 100_001)
    response = request(
        user_id=account(),
        files=fasta_upload(content),
    )

    assert response.status_code == 422
    assert "100,000" in response.json()["detail"]


def test_genome_analysis_rejects_missing_window_size(genome_api):
    account, request = genome_api
    response = request(
        user_id=account(),
        files=fasta_upload(">genome_1\nATGC\n"),
        data={"include_windows": "true"},
    )

    assert response.status_code == 422
    assert "window_size is required" in response.json()["detail"]


@pytest.mark.parametrize(
    ("data", "detail"),
    [
        (
            {"include_windows": "true", "window_size": "0"},
            "window_size must be greater than zero",
        ),
        (
            {"include_windows": "true", "window_size": "4", "step_size": "0"},
            "step_size must be greater than zero",
        ),
        (
            {"include_windows": "true", "window_size": "5"},
            "window_size cannot exceed sequence length",
        ),
        (
            {"window_size": "2"},
            "require include_windows",
        ),
    ],
)
def test_genome_analysis_rejects_invalid_window_parameters(
    genome_api,
    data,
    detail,
):
    account, request = genome_api
    response = request(
        user_id=account(),
        files=fasta_upload(">genome_1\nATGC\n"),
        data=data,
    )

    assert response.status_code == 422
    assert detail.lower() in response.json()["detail"].lower()


def test_genome_analysis_rejects_invalid_utf8(genome_api):
    account, request = genome_api
    response = request(
        user_id=account(),
        files={
            "file": (
                "sample.fasta",
                b">genome_1\nATGC\xff",
                "text/plain",
            )
        },
    )

    assert response.status_code == 422
    assert "utf-8" in response.json()["detail"].lower()


def test_genome_analysis_returns_comparative_statistics(genome_api):
    account, request = genome_api
    response = request(
        user_id=account(),
        files=fasta_upload(">genome_1\nATGC\n>genome_2\nGGGGCCCC\n>genome_3\nAAAA\n"),
    )

    assert response.status_code == 200
    comparison = response.json()["analyses"]["comparison"]

    assert comparison["sequence_count"] == 3
    assert comparison["total_length"] == 16
    assert comparison["length_range"]["minimum"] == 4
    assert comparison["length_range"]["maximum"] == 8
    assert comparison["GC_content"]["mean"] == 50.0
    assert len(comparison["sequences"]) == 3


def test_genome_analysis_returns_null_alignments_by_default(genome_api):
    account, request = genome_api
    response = request(
        user_id=account(),
        files=fasta_upload(">genome_1\nATGC\n>genome_2\nATCC\n"),
    )

    assert response.status_code == 200
    assert response.json()["analyses"]["alignments"] is None


def test_genome_analysis_returns_pairwise_alignments(genome_api):
    account, request = genome_api
    response = request(
        user_id=account(),
        files=fasta_upload(">genome_1\nATGC\n>genome_2\nATCC\n>genome_3\nATGA\n"),
        data={"include_alignments": "true"},
    )

    assert response.status_code == 200
    alignments = response.json()["analyses"]["alignments"]

    assert alignments["mode"] == "global"
    assert alignments["pair_count"] == 3
    assert len(alignments["pairs"]) == 3

    pair = next(
        item
        for item in alignments["pairs"]
        if item["sequence1_id"] == "genome_1" and item["sequence2_id"] == "genome_2"
    )

    assert pair["percent_identity"] == 75.0
    assert pair["conserved_positions"] == [1, 2, 4]
    assert pair["variable_positions"] == [3]
    assert pair["conserved_position_count"] == 3
    assert pair["variable_position_count"] == 1


def test_genome_analysis_supports_local_alignment(genome_api):
    account, request = genome_api
    response = request(
        user_id=account(),
        files=fasta_upload(">genome_1\nGGGATGCAAA\n>genome_2\nTTTATGCTTT\n"),
        data={
            "include_alignments": "true",
            "alignment_mode": "local",
        },
    )

    assert response.status_code == 200
    alignments = response.json()["analyses"]["alignments"]

    assert alignments["mode"] == "local"
    assert alignments["pair_count"] == 1
    assert alignments["pairs"][0]["mode"] == "local"


def test_genome_analysis_rejects_invalid_alignment_mode(genome_api):
    account, request = genome_api
    response = request(
        user_id=account(),
        files=fasta_upload(">genome_1\nATGC\n>genome_2\nATCC\n"),
        data={
            "include_alignments": "true",
            "alignment_mode": "invalid",
        },
    )

    assert response.status_code == 422
    assert "alignment_mode" in response.json()["detail"]


def test_genome_analysis_rejects_too_many_alignment_records(genome_api):
    account, request = genome_api
    content = "".join(f">genome_{index}\nATGC\n" for index in range(6))
    response = request(
        user_id=account(),
        files=fasta_upload(content),
        data={"include_alignments": "true"},
    )

    assert response.status_code == 422
    assert "at most 5" in response.json()["detail"]


def test_genome_analysis_rejects_overlong_alignment_sequence(genome_api):
    account, request = genome_api
    content = ">genome_1\n" + ("A" * 2_001) + "\n>genome_2\nATGC\n"
    response = request(
        user_id=account(),
        files=fasta_upload(content),
        data={"include_alignments": "true"},
    )

    assert response.status_code == 422
    assert "2000-base alignment limit" in response.json()["detail"]


def test_genome_analysis_reports_gap_positions(genome_api):
    account, request = genome_api
    response = request(
        user_id=account(),
        files=fasta_upload(">genome_1\nACGT\n>genome_2\nACGTT\n"),
        data={"include_alignments": "true"},
    )

    assert response.status_code == 200
    pair = response.json()["analyses"]["alignments"]["pairs"][0]

    assert pair["gap_positions"]
    assert pair["gap_position_count"] == len(pair["gap_positions"])
    assert not set(pair["gap_positions"]) & set(pair["conserved_positions"])
    assert not set(pair["gap_positions"]) & set(pair["variable_positions"])
