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
def api(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-key-that-is-at-least-32-bytes")
    engine = create_database_engine(load_database_settings({"APP_ENV": "testing"}))
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)
    settings = load_auth_settings()
    app = create_app(factory)

    def account(role="researcher"):
        with factory() as session:
            user = create_user(
                session, f"{role}@example.com", "Strong-Password-123!", role=role
            )
            session.commit()
            return user.id

    def request(user_id=None, content=">coding\nATGGCTTAA\n", data=None):
        headers = {}
        if user_id:
            headers["Authorization"] = (
                f"Bearer {create_access_token(user_id, settings)}"
            )

        async def send():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                return await client.post(
                    "/api/v1/orfs/analyze",
                    headers=headers,
                    files={
                        "file": (
                            "sample.fasta",
                            content if isinstance(content, bytes) else content.encode(),
                            "text/plain",
                        )
                    },
                    data=data,
                )

        return asyncio.run(send())

    yield account, request
    engine.dispose()


def test_orf_endpoint_returns_analysis(api):
    account, request = api
    response = request(account())
    assert response.status_code == 200
    result = response.json()["analyses"]["sequences"][0]
    assert result["sequence_id"] == "coding"
    assert result["orf_count"] == 1
    assert result["orfs"][0]["protein_sequence"] == "MA"
    assert result["orfs"][0]["start"] == 0
    assert result["orfs"][0]["end"] == 9


def test_orf_endpoint_supports_admin(api):
    account, request = api
    assert request(account("admin")).status_code == 200


def test_orf_endpoint_requires_authentication(api):
    _, request = api
    assert request().status_code == 401


def test_orf_endpoint_rejects_viewer(api):
    account, request = api
    assert request(account("viewer")).status_code == 403


def test_orf_endpoint_rejects_invalid_fasta(api):
    account, request = api
    assert request(account(), content="not fasta").status_code == 422


def test_orf_endpoint_rejects_zero_minimum_length(api):
    account, request = api
    assert request(account(), data={"min_orf_length": "0"}).status_code == 422


def test_orf_endpoint_rejects_unknown_genetic_code(api):
    account, request = api
    assert request(account(), data={"table": "not-a-genetic-code"}).status_code == 422


def test_orf_endpoint_rejects_oversized_upload(api):
    account, request = api
    content = ">coding\n" + "A" * (1024 * 1024)
    assert request(account(), content=content).status_code == 413


def test_orf_endpoint_rejects_empty_upload(api):
    account, request = api
    assert request(account(), content="").status_code == 422


def test_orf_endpoint_rejects_invalid_utf8(api):
    account, request = api
    assert request(account(), content=bytes([255, 254])).status_code == 422


def test_orf_endpoint_rejects_more_than_maximum_records(api):
    account, request = api
    content = "".join(f">sequence_{index}\nATG\n" for index in range(51))
    assert request(account(), content=content).status_code == 422


def test_orf_endpoint_rejects_duplicate_sequence_ids(api):
    account, request = api
    content = ">duplicate\nATGTAA\n>duplicate\nATGTAA\n"
    assert request(account(), content=content).status_code == 422


def test_orf_endpoint_rejects_empty_sequence(api):
    account, request = api
    assert request(account(), content=">empty\n").status_code == 422


def test_orf_endpoint_rejects_overlong_sequence(api):
    account, request = api
    content = ">long_sequence\n" + "A" * 10001
    assert request(account(), content=content).status_code == 422


def test_orf_endpoint_rejects_non_fasta_text(api):
    account, request = api
    response = request(account(), content="not a FASTA file")
    assert response.status_code == 422
    assert (
        response.json()["detail"] == "The uploaded file could not be parsed as FASTA."
    )


def test_orf_endpoint_rejects_no_parsed_records(api, monkeypatch):
    monkeypatch.setattr(
        "bio_toolkit.api.orfs.SeqIO.parse", lambda *_args, **_kwargs: iter(())
    )
    account, request = api
    response = request(account())
    assert response.status_code == 422
    assert (
        response.json()["detail"]
        == "No FASTA sequences were found in the uploaded file."
    )
