import asyncio
from importlib.metadata import PackageNotFoundError

import httpx

import bio_toolkit.api.app as api_app
from bio_toolkit.api.app import create_app


def request_api(path: str) -> httpx.Response:
    async def make_request() -> httpx.Response:
        transport = httpx.ASGITransport(app=create_app())
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.get(path)

    return asyncio.run(make_request())


def test_api_health_endpoint() -> None:
    response = request_api("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "computational-biology-ai-toolkit",
    }


def test_api_openapi_documentation() -> None:
    response = request_api("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == "Computational Biology AI Toolkit API"
    assert "/api/v1/health" in schema["paths"]


def test_api_health_response_is_json() -> None:
    response = request_api("/api/v1/health")

    assert response.headers["content-type"].startswith("application/json")


def test_api_version_fallback_when_package_metadata_is_missing(
    monkeypatch,
) -> None:
    def missing_package_version(_: str) -> str:
        raise PackageNotFoundError

    monkeypatch.setattr(api_app, "version", missing_package_version)

    assert api_app.create_app().version == "0.0.0"


def test_api_lifespan_initializes_and_disposes_database(monkeypatch) -> None:
    class FakeEngine:
        disposed = False

        def dispose(self) -> None:
            self.disposed = True

    engine = FakeEngine()
    session_factory = object()
    monkeypatch.setattr(api_app, "load_database_settings", lambda: object())
    monkeypatch.setattr(api_app, "create_database_engine", lambda _: engine)
    monkeypatch.setattr(
        api_app,
        "create_session_factory",
        lambda _: session_factory,
    )

    app = create_app()

    async def run_lifespan() -> None:
        async with app.router.lifespan_context(app):
            assert app.state.session_factory is session_factory
            assert not engine.disposed

    asyncio.run(run_lifespan())
    assert engine.disposed


def test_api_lifespan_accepts_injected_session_factory(monkeypatch) -> None:
    session_factory = object()

    def unexpected_database_initialization():
        raise AssertionError("Database initialization should be bypassed.")

    monkeypatch.setattr(
        api_app,
        "load_database_settings",
        unexpected_database_initialization,
    )

    app = create_app(session_factory=session_factory)

    async def run_lifespan() -> None:
        async with app.router.lifespan_context(app):
            assert app.state.session_factory is session_factory

    asyncio.run(run_lifespan())


def test_web_interface_serves_html() -> None:
    response = request_api("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert 'id="login-form"' in response.text
    assert 'id="workspace-view"' in response.text
    assert 'id="genomes-nav-link"' in response.text
    assert 'id="genomes-view"' in response.text
    assert 'id="genome-analysis-form"' in response.text
    assert 'id="genome-include-windows"' in response.text


def test_web_stylesheet_is_served() -> None:
    response = request_api("/static/app.css")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/css")
    assert len(response.text) > 0


def test_web_javascript_is_served() -> None:
    response = request_api("/static/app.js")

    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]
    assert len(response.text) > 0
    assert "function renderGenomeAnalysis(" in response.text
    assert "async function submitGenomeAnalysis(" in response.text
    assert "/api/v1/genomes/analyze" in response.text
    assert "genomes-nav-link" in response.text
