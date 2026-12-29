import asyncio

import httpx
import pytest
from Bio.Seq import Seq

from bio_toolkit.api.app import create_app
from bio_toolkit.api.security import create_access_token, load_auth_settings
from bio_toolkit.api.users import create_user
from bio_toolkit.persistence.config import load_database_settings
from bio_toolkit.persistence.database import (
    create_database_engine,
    create_session_factory,
)
from bio_toolkit.persistence.models import Base

FORWARD = "ATGCGTACGTAGCTAGCT"
REVERSE = "ACGATTCGAGTACGATCA"
TEMPLATE = FORWARD + "A" * 70 + str(Seq(REVERSE).reverse_complement())

VALID_PAYLOAD = {
    "template": TEMPLATE,
    "min_length": 18,
    "max_length": 18,
    "min_gc": 40,
    "max_gc": 60,
    "min_tm": 50,
    "max_tm": 60,
    "min_amplicon_size": 100,
    "max_amplicon_size": 110,
    "max_results": 100,
}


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

    def request(user_id=None, payload=None):
        headers = {}
        if user_id:
            headers["Authorization"] = (
                f"Bearer {create_access_token(user_id, settings)}"
            )

        async def send():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as client:
                return await client.post(
                    "/api/v1/primers/design",
                    headers=headers,
                    json=VALID_PAYLOAD if payload is None else payload,
                )

        return asyncio.run(send())

    yield account, request
    engine.dispose()


def test_primer_endpoint_returns_design_results(api):
    account, request = api
    response = request(account())

    assert response.status_code == 200
    body = response.json()
    assert body["template_length"] == len(TEMPLATE)
    assert body["primer_pair_count"] > 0

    matching = [
        pair
        for pair in body["primer_pairs"]
        if pair["forward_primer"] == FORWARD and pair["reverse_primer"] == REVERSE
    ]
    assert matching
    assert matching[0]["forward_start"] == 1
    assert matching[0]["reverse_start"] == 89
    assert matching[0]["reverse_end"] == 106
    assert matching[0]["amplicon_size"] == 106
    assert matching[0]["compatible"] is True


def test_primer_endpoint_supports_admin(api):
    account, request = api
    assert request(account("admin")).status_code == 200


def test_primer_endpoint_requires_authentication(api):
    _, request = api
    assert request().status_code == 401


def test_primer_endpoint_rejects_viewer(api):
    account, request = api
    assert request(account("viewer")).status_code == 403


def test_primer_endpoint_rejects_invalid_template(api):
    account, request = api
    payload = {**VALID_PAYLOAD, "template": "ATGCGTN"}
    assert request(account(), payload).status_code == 422


def test_primer_endpoint_rejects_invalid_length_relationship(api):
    account, request = api
    payload = {**VALID_PAYLOAD, "min_length": 25, "max_length": 18}
    assert request(account(), payload).status_code == 422


def test_primer_endpoint_rejects_invalid_gc_relationship(api):
    account, request = api
    payload = {**VALID_PAYLOAD, "min_gc": 70, "max_gc": 60}
    assert request(account(), payload).status_code == 422


def test_primer_endpoint_rejects_oversized_template(api):
    account, request = api
    payload = {**VALID_PAYLOAD, "template": "A" * 10001}
    assert request(account(), payload).status_code == 422


def test_primer_endpoint_returns_empty_results_when_no_candidates_match(api):
    account, request = api
    payload = {
        **VALID_PAYLOAD,
        "template": "ATATATATATATATATATATATATATATATATATATATAT",
        "min_gc": 40,
        "max_gc": 60,
    }
    response = request(account(), payload)

    assert response.status_code == 200
    assert response.json()["primer_pair_count"] == 0
    assert response.json()["primer_pairs"] == []


def test_primer_endpoint_rejects_unknown_request_fields(api):
    account, request = api
    payload = {**VALID_PAYLOAD, "unexpected": True}
    assert request(account(), payload).status_code == 422
