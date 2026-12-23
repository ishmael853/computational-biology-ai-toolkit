from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version

from fastapi import FastAPI
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from bio_toolkit.api.auth import router as auth_router
from bio_toolkit.api.experiments import router as experiments_router
from bio_toolkit.persistence.config import load_database_settings
from bio_toolkit.persistence.database import (
    create_database_engine,
    create_session_factory,
)


def _package_version() -> str:
    try:
        return version("computational-biology-ai-toolkit")
    except PackageNotFoundError:
        return "0.0.0"


def create_app(
    session_factory: sessionmaker | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if session_factory is not None:
            yield
            return

        settings = load_database_settings()
        engine: Engine = create_database_engine(settings)
        app.state.session_factory = create_session_factory(engine)
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(
        title="Computational Biology AI Toolkit API",
        description="REST API for scientific AI evaluation and experiment management.",
        version=_package_version(),
        lifespan=lifespan,
    )

    if session_factory is not None:
        app.state.session_factory = session_factory

    @app.get("/api/v1/health", tags=["health"])
    def health_check() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "computational-biology-ai-toolkit",
        }

    app.include_router(auth_router)
    app.include_router(experiments_router)

    return app
