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
def protein_api(session_factory, monkeypatch):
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
                    "/api/v1/proteins/analyze",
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


def test_protein_analysis_returns_sequence_and_property_results(protein_api):
    account, request = protein_api
    researcher_id = account()
    fasta = ">protein_1\nMKWVTFISLLFLFSSAYS\n>protein_2\nMKWVTFISLLFLFSSAYA\n"

    response = request(
        user_id=researcher_id,
        files=fasta_upload(fasta),
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["record_count"] == 2
    assert len(payload["analyses"]["sequence"]) == 2
    assert len(payload["analyses"]["properties"]) == 2
    assert payload["analyses"]["sequence"][0]["sequence_id"] == "protein_1"
    assert payload["analyses"]["sequence"][0]["length"] == 18
    assert payload["analyses"]["sequence"][0]["amino_acid_composition"]["M"] == 1
    assert payload["analyses"]["properties"][0]["molecular_weight_da"] > 0
    assert payload["analyses"]["motifs"] == []
    assert payload["analyses"]["similarity"] == []
    assert payload["analysis_errors"] == []


def test_protein_analysis_supports_motifs_and_pairwise_alignment(protein_api):
    account, request = protein_api
    researcher_id = account()
    fasta = ">protein_1\nMKWVTFISLLFLFSSAYS\n>protein_2\nMKWVTFISLLFLFSSAYA\n"

    response = request(
        user_id=researcher_id,
        files=fasta_upload(fasta),
        data={
            "motifs": "MKW,LLF",
            "include_similarity": "true",
            "alignment_mode": "global",
        },
    )

    assert response.status_code == 200
    analyses = response.json()["analyses"]
    assert len(analyses["motifs"]) == 2
    assert analyses["motifs"][0]["total_matches"] >= 1
    assert len(analyses["similarity"]) == 1
    alignment = analyses["similarity"][0]
    assert alignment["sequence_id_1"] == "protein_1"
    assert alignment["sequence_id_2"] == "protein_2"
    assert alignment["percentage_identity"] > 0


def test_protein_analysis_can_skip_properties(protein_api):
    account, request = protein_api
    researcher_id = account()

    response = request(
        user_id=researcher_id,
        files=fasta_upload(">protein_1\nMKWVTFIS\n"),
        data={"include_properties": "false"},
    )

    assert response.status_code == 200
    assert response.json()["analyses"]["properties"] == []


def test_protein_analysis_reports_unsupported_ambiguous_residues(protein_api):
    account, request = protein_api
    researcher_id = account()
    fasta = ">ambiguous_protein\nMKWVBTFIS\n>standard_protein\nMKWVTFIS\n"

    response = request(
        user_id=researcher_id,
        files=fasta_upload(fasta),
        data={
            "motifs": "MKW",
            "include_similarity": "true",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["analyses"]["sequence"][0]["ambiguous_count"] == 1
    assert len(payload["analyses"]["properties"]) == 1
    assert len(payload["analyses"]["motifs"]) == 1
    assert len(payload["analyses"]["similarity"]) == 0
    assert {
        (error["sequence_id"], error["analysis"])
        for error in payload["analysis_errors"]
    } == {
        ("ambiguous_protein", "properties"),
        ("ambiguous_protein", "motifs"),
        ("ambiguous_protein:standard_protein", "similarity"),
    }


def test_protein_analysis_requires_authentication(protein_api):
    _, request = protein_api

    response = request(files=fasta_upload(">protein_1\nMKWVTFIS\n"))

    assert response.status_code == 401


def test_protein_analysis_rejects_viewer_role(protein_api):
    account, request = protein_api
    viewer_id = account("viewer")

    response = request(
        user_id=viewer_id,
        files=fasta_upload(">protein_1\nMKWVTFIS\n"),
    )

    assert response.status_code == 403


@pytest.mark.parametrize(
    ("content", "expected_detail"),
    [
        ("", "The uploaded FASTA file is empty."),
        ("not a fasta sequence", "The uploaded file could not be parsed as FASTA."),
        (
            ">empty_protein\n",
            "Every FASTA record must have an identifier and sequence.",
        ),
    ],
)
def test_protein_analysis_rejects_invalid_fasta(
    protein_api,
    content,
    expected_detail,
):
    account, request = protein_api
    researcher_id = account()

    response = request(
        user_id=researcher_id,
        files=fasta_upload(content),
    )

    assert response.status_code == 422
    assert response.json()["detail"] == expected_detail


def test_protein_analysis_rejects_oversized_upload(protein_api):
    account, request = protein_api
    researcher_id = account()

    response = request(
        user_id=researcher_id,
        files={
            "file": (
                "large.fasta",
                b">protein\n" + b"A" * (1024 * 1024),
                "text/plain",
            )
        },
    )

    assert response.status_code == 413


def test_protein_analysis_rejects_invalid_alignment_mode(protein_api):
    account, request = protein_api
    researcher_id = account()

    response = request(
        user_id=researcher_id,
        files=fasta_upload(">protein_1\nMKWVTFIS\n"),
        data={"alignment_mode": "invalid"},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == ("alignment_mode must be 'global' or 'local'.")


def test_protein_analysis_rejects_too_many_records(protein_api):
    account, request = protein_api
    researcher_id = account()
    fasta = "".join(f">protein_{index}\nMKWVTFIS\n" for index in range(51))

    response = request(
        user_id=researcher_id,
        files=fasta_upload(fasta),
    )

    assert response.status_code == 422
    assert "maximum of 50" in response.json()["detail"]


def test_protein_analysis_limits_pairwise_alignment_records(protein_api):
    account, request = protein_api
    researcher_id = account()
    fasta = "".join(f">protein_{index}\nMKWVTFIS\n" for index in range(11))

    response = request(
        user_id=researcher_id,
        files=fasta_upload(fasta),
        data={"include_similarity": "true"},
    )

    assert response.status_code == 422
    assert "limited to 10" in response.json()["detail"]


def test_protein_analysis_rejects_too_many_motifs(protein_api):
    account, request = protein_api
    researcher_id = account()
    motifs = ",".join([f"A{aa}" for aa in "ACDEFGHIKLMNPQRSTVWY"] + ["CC"])

    response = request(
        user_id=researcher_id,
        files=fasta_upload(">protein_1\nMKWVTFIS\n"),
        data={"motifs": motifs},
    )

    assert response.status_code == 422
    assert "No more than 20 motifs" in response.json()["detail"]


def test_protein_analysis_rejects_overlong_motif(protein_api):
    account, request = protein_api
    researcher_id = account()

    response = request(
        user_id=researcher_id,
        files=fasta_upload(">protein_1\nMKWVTFIS\n"),
        data={"motifs": "M" * 101},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Motifs must contain between 1 and 100 characters."
    )


def test_protein_analysis_rejects_empty_motif(protein_api):
    account, request = protein_api
    researcher_id = account()

    response = request(
        user_id=researcher_id,
        files=fasta_upload(">protein_1\nMKWVTFIS\n"),
        data={"motifs": "MKW,,LLF"},
    )

    assert response.status_code == 422


def test_protein_analysis_rejects_invalid_utf8(protein_api):
    account, request = protein_api
    researcher_id = account()

    response = request(
        user_id=researcher_id,
        files={"file": ("invalid.fasta", b"\xff\xfe", "text/plain")},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "FASTA files must use UTF-8 encoding."


def test_protein_analysis_rejects_fasta_parser_exception(protein_api, monkeypatch):
    from bio_toolkit.api import proteins

    account, request = protein_api
    researcher_id = account()

    def raise_parser_error(*args, **kwargs):
        raise ValueError("Invalid FASTA")

    monkeypatch.setattr(proteins.SeqIO, "parse", raise_parser_error)

    response = request(
        user_id=researcher_id,
        files=fasta_upload(">protein_1\nMKWVTFIS\n"),
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "The uploaded file could not be parsed as FASTA."
    )


def test_protein_analysis_rejects_empty_parser_results(protein_api, monkeypatch):
    from bio_toolkit.api import proteins

    account, request = protein_api
    researcher_id = account()

    monkeypatch.setattr(proteins.SeqIO, "parse", lambda *args, **kwargs: iter(()))

    response = request(
        user_id=researcher_id,
        files=fasta_upload(">protein_1\nMKWVTFIS\n"),
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "No FASTA sequences were found in the uploaded file."
    )


def test_protein_analysis_rejects_overlong_sequence(protein_api):
    account, request = protein_api
    researcher_id = account()

    response = request(
        user_id=researcher_id,
        files=fasta_upload(">long_protein\n" + "A" * 100_001),
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Sequence 'long_protein' exceeds the 100,000-residue limit."
    )


def domain_table_upload(content=None):
    if content is None:
        fields = [
            "PF00001",
            "PF00001.1",
            "9",
            "protein_1",
            "-",
            "18",
            "1e-20",
            "80.0",
            "0.1",
            "1",
            "1",
            "1e-18",
            "1e-18",
            "75.0",
            "0.0",
            "1",
            "9",
            "2",
            "10",
            "1",
            "11",
            "0.95",
            "Protein domain",
        ]
        content = "# HMMER3/f [synthetic test fixture]\n" + " ".join(fields) + "\n"
    return {
        "domain_file": (
            "domains.domtblout",
            content.encode("utf-8"),
            "text/plain",
        )
    }


def test_protein_analysis_returns_empty_optional_annotation_results(protein_api):
    account, request = protein_api
    response = request(
        user_id=account(),
        files=fasta_upload(">protein_1\nMKWVTFISLLFLFSSAYS\n"),
    )

    assert response.status_code == 200
    analyses = response.json()["analyses"]
    assert analyses["domains"] == []
    assert analyses["secondary_structure"] == []


def test_protein_analysis_accepts_hmmer_domain_table(protein_api):
    account, request = protein_api
    response = request(
        user_id=account(),
        files={
            **fasta_upload(">protein_1\nMKWVTFISLLFLFSSAYS\n"),
            **domain_table_upload(),
        },
    )

    assert response.status_code == 200
    domains = response.json()["analyses"]["domains"]
    assert len(domains) == 1
    assert domains[0]["sequence_id"] == "protein_1"
    assert domains[0]["domain_count"] == 1
    assert domains[0]["domains"][0]["domain_accession"] == "PF00001.1"
    assert domains[0]["domains"][0]["start"] == 2
    assert domains[0]["domains"][0]["end"] == 10


def test_protein_analysis_accepts_secondary_structure_assignments(protein_api):
    account, request = protein_api
    response = request(
        user_id=account(),
        files=fasta_upload(">protein_1\nMKWVTFISLLFLFSSAYS\n"),
        data={"secondary_structure_assignments": '{"protein_1":"HHHCCCCEEHHHCCCCEE"}'},
    )

    assert response.status_code == 200
    results = response.json()["analyses"]["secondary_structure"]
    assert len(results) == 1
    assert results[0]["sequence_id"] == "protein_1"
    assert results[0]["protein_length"] == 18
    assert results[0]["helix_count"] == 6
    assert results[0]["sheet_count"] == 4
    assert results[0]["coil_count"] == 8
    assert len(results[0]["residues"]) == 18


@pytest.mark.parametrize(
    "assignments",
    [
        "not-json",
        '["HHHCCCCEEHHHCCCCEE"]',
        '{"other_protein":"HHHCCCCEEHHHCCCCEE"}',
        '{"protein_1":"HHH"}',
        '{"protein_1":"HHHCCCCEEHHHCCCCEX"}',
    ],
)
def test_protein_analysis_rejects_invalid_secondary_structure_assignments(
    protein_api,
    assignments,
):
    account, request = protein_api
    response = request(
        user_id=account(),
        files=fasta_upload(">protein_1\nMKWVTFISLLFLFSSAYS\n"),
        data={"secondary_structure_assignments": assignments},
    )

    assert response.status_code == 422


def test_protein_analysis_rejects_malformed_hmmer_domain_table(protein_api):
    account, request = protein_api
    response = request(
        user_id=account(),
        files={
            **fasta_upload(">protein_1\nMKWVTFISLLFLFSSAYS\n"),
            **domain_table_upload("not a valid HMMER domain table\n"),
        },
    )

    assert response.status_code == 422


def test_protein_analysis_rejects_duplicate_fasta_identifiers(protein_api):
    account, request = protein_api
    response = request(
        user_id=account(),
        files=fasta_upload(
            ">protein_1\nMKWVTFISLLFLFSSAYS\n>protein_1\nMKWVTFISLLFLFSSAYS\n"
        ),
        data={"secondary_structure_assignments": '{"protein_1":"HHHCCCCEEHHHCCCCEE"}'},
    )

    assert response.status_code == 422
    assert "unique" in response.json()["detail"].lower()


def test_protein_analysis_rejects_oversized_secondary_structure_assignments(
    protein_api,
):
    account, request = protein_api
    response = request(
        user_id=account(),
        files=fasta_upload(">protein_1\nMKWVTFISLLFLFSSAYS\n"),
        data={"secondary_structure_assignments": " " * (1024 * 1024 + 1)},
    )

    assert response.status_code == 400
