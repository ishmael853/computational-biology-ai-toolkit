from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from bio_toolkit.api.admin import router as admin_router
from bio_toolkit.api.auth import router as auth_router
from bio_toolkit.api.experiments import router as experiments_router
from bio_toolkit.api.genomes import router as genomes_router
from bio_toolkit.api.orfs import router as orfs_router
from bio_toolkit.api.primers import router as primers_router
from bio_toolkit.api.proteins import router as proteins_router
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

    web_dir = Path(__file__).resolve().parent.parent / "web"
    app.mount("/static", StaticFiles(directory=web_dir), name="static")

    @app.get("/", include_in_schema=False)
    def web_interface() -> FileResponse:
        return FileResponse(web_dir / "index.html")

    app.include_router(auth_router)
    app.include_router(admin_router)
    app.include_router(experiments_router)
    app.include_router(genomes_router)
    app.include_router(proteins_router)
    app.include_router(orfs_router)
    app.include_router(primers_router)

    return app


app = create_app()
