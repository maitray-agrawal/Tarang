from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routes import (
    events,
    failures,
    fusion,
    machines,
    replay,
    runs,
    sensors,
    stream,
    stubs,
    trust,
)
from app.core.config import Settings, get_settings
from app.core.db import build_engine, init_db, make_session_factory
from app.core.logging import configure_logging
from app.repositories import TarangRepository
from app.sensor_intelligence.signal_dna import (
    SignalDNAHealthProvider,
    build_default_health_provider,
)
from app.services.dataset_source import DatasetFrameSource, FrameSource
from app.services.faults import FaultService
from app.services.health import HealthProvider
from app.services.replay import DEV_ALLOWED_ENVS, PROD_ENVS, DevFrameSource, ReplayService

APP_VERSION = "0.1.0"
logger = logging.getLogger(__name__)


def _error_payload(code: str, message: str) -> dict[str, dict[str, str]]:
    return {"error": {"code": code, "message": message}}


def _http_code_slug(status_code: int) -> str:
    mapping = {
        400: "bad_request",
        404: "not_found",
        422: "validation_error",
        501: "not_implemented",
        503: "service_unavailable",
    }
    return mapping.get(status_code, f"http_{status_code}")


def resolve_replay_source_mode(tarang_env: str, replay_source: str) -> str:
    """Resolve effective REPLAY_SOURCE mode, enforcing dataset replay in production."""
    env_norm = tarang_env.strip().lower()
    raw_mode = replay_source.strip().lower() or "auto"
    if env_norm in PROD_ENVS:
        if raw_mode == "dev":
            logger.warning(
                "TARANG_ENV=%s forbids REPLAY_SOURCE='dev'; resolving to 'dataset'",
                tarang_env,
            )
        return "dataset"
    return raw_mode


def _select_replay_source(
    settings: Settings,
    *,
    health_provider: HealthProvider,
    fault_service: FaultService,
) -> FrameSource | None:
    """Select Replay FrameSource by REPLAY_SOURCE and TARANG_ENV settings."""
    env_norm = settings.TARANG_ENV.strip().lower()
    mode = resolve_replay_source_mode(settings.TARANG_ENV, settings.REPLAY_SOURCE)
    data_dir = settings.DATA_DIR.strip() or None

    if mode == "dataset":
        try:
            return DatasetFrameSource(
                data_dir=data_dir,
                health_provider=health_provider,
                fault_service=fault_service,
            )
        except FileNotFoundError:
            logger.error(
                "DatasetFrameSource unavailable for REPLAY_SOURCE='dataset' (DATA_DIR=%r)",
                data_dir,
            )
            return None
    if mode == "auto":
        try:
            return DatasetFrameSource(
                data_dir=data_dir,
                health_provider=health_provider,
                fault_service=fault_service,
            )
        except FileNotFoundError:
            logger.warning("REPLAY_SOURCE=auto dataset files missing; falling back by TARANG_ENV")
    return DevFrameSource(settings.TARANG_ENV) if env_norm in DEV_ALLOWED_ENVS else None


def create_app(
    settings_override: Settings | None = None,
    *,
    health_provider: HealthProvider | None = None,
    fault_service: FaultService | None = None,
) -> FastAPI:
    """Construct and configure the FastAPI application."""
    settings = settings_override or get_settings()
    configure_logging()

    engine = build_engine(settings.DATABASE_URL)
    init_db(engine)
    session_factory = make_session_factory(engine)
    repository = TarangRepository(session_factory)

    active_health_provider = health_provider or build_default_health_provider(settings.MODEL_DIR)
    active_fault_service = fault_service or FaultService(repository=repository)
    source = _select_replay_source(
        settings,
        health_provider=active_health_provider,
        fault_service=active_fault_service,
    )
    replay_service = ReplayService(
        source=source,
        repository=repository,
        health_provider=active_health_provider,
        fault_service=active_fault_service,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        init_db(application.state.engine)
        logger.info(
            "TARANG API startup complete (TARANG_ENV=%s, REPLAY_SOURCE=%s)",
            settings.TARANG_ENV,
            settings.REPLAY_SOURCE,
        )
        yield
        application.state.engine.dispose()

    application = FastAPI(
        title="TARANG API",
        description="When Sensors Fail, Intelligence Continues.",
        version=APP_VERSION,
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.state.engine = engine
    application.state.repository = repository
    application.state.health_provider = active_health_provider
    application.state.fault_service = active_fault_service
    application.state.replay_service = replay_service

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(_http_code_slug(exc.status_code), str(exc.detail)),
        )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=_error_payload("validation_error", str(exc.errors())),
        )

    @application.exception_handler(RuntimeError)
    async def runtime_exception_handler(_request: Request, exc: RuntimeError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content=_error_payload("replay_source_unavailable", str(exc)),
        )

    @application.exception_handler(Exception)
    async def generic_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception")
        return JSONResponse(
            status_code=500,
            content=_error_payload("internal_error", str(exc)),
        )

    @application.get("/health")
    def health() -> dict[str, Any]:
        """Return service health and model readiness status."""
        return {
            "status": "ok",
            "version": APP_VERSION,
            "model_loaded": isinstance(active_health_provider, SignalDNAHealthProvider),
        }

    application.include_router(machines.router)
    application.include_router(runs.router)
    application.include_router(replay.router)
    application.include_router(sensors.router)
    application.include_router(failures.router)
    application.include_router(fusion.router)
    application.include_router(trust.router)
    application.include_router(events.router)
    application.include_router(stubs.router)
    application.include_router(stream.router)

    return application


app = create_app()
