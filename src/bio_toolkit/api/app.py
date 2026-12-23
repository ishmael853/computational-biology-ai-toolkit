from importlib.metadata import PackageNotFoundError, version

from fastapi import FastAPI


def _package_version() -> str:
    try:
        return version("computational-biology-ai-toolkit")
    except PackageNotFoundError:
        return "0.0.0"


def create_app() -> FastAPI:
    app = FastAPI(
        title="Computational Biology AI Toolkit API",
        description="REST API for scientific AI evaluation and experiment management.",
        version=_package_version(),
    )

    @app.get("/api/v1/health", tags=["health"])
    def health_check() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "computational-biology-ai-toolkit",
        }

    return app
