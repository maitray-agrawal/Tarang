from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings

APP_VERSION = "0.1.0"


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title="TARANG API",
        description="When Sensors Fail, Intelligence Continues.",
        version=APP_VERSION,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, object]:
        """Return service health and model readiness status."""
        return {
            "status": "ok",
            "version": APP_VERSION,
            "model_loaded": False,
        }

    return app


app = create_app()
