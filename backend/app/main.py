from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.deps import no_extra_query
from app.api.routes import (
    events,
    experiments,
    failures,
    fusion,
    machines,
    reconstruction,
    recovery,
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
from app.core.security import (
    SESSION_COOKIE_NAME,
    SESSION_ID_REGEX,
    SlidingWindowRateLimiter,
    WebSocketConnectionManager,
    get_client_ip,
    sanitize_error_message,
)
from app.repositories import TarangRepository
from app.sensor_intelligence.signal_dna import (
    SignalDNAHealthProvider,
    build_default_health_provider,
)
from app.services.dataset_source import DatasetFrameSource, FrameSource
from app.services.faults import FaultService
from app.services.health import HealthProvider
from app.services.inference import InferenceService
from app.services.reconstruction import ReconstructionService
from app.services.recovery import RecoveryService
from app.services.replay import (
    DEV_ALLOWED_ENVS,
    PROD_ENVS,
    DevFrameSource,
    ReplayService,
    SessionReplayManager,
)

APP_VERSION = "0.1.0"
logger = logging.getLogger(__name__)
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _error_payload(code: str, message: str) -> dict[str, dict[str, str]]:
    return {"error": {"code": code, "message": message}}


def _http_code_slug(status_code: int) -> str:
    mapping = {
        400: "bad_request",
        404: "not_found",
        413: "payload_too_large",
        422: "validation_error",
        429: "rate_limited",
        500: "internal_error",
        501: "not_implemented",
        503: "service_unavailable",
        504: "handler_timeout",
    }
    return mapping.get(status_code, f"http_{status_code}")


def _validate_model_dir(settings: Settings) -> None:
    """Enforce fixed model_store location and block '..' traversal."""
    model_path = Path(settings.MODEL_DIR)
    if ".." in model_path.parts:
        raise ValueError("MODEL_DIR path traversal is forbidden.")
    if settings.is_prod and model_path.name != "model_store":
        raise ValueError("Production MODEL_DIR must reference fixed 'model_store' directory.")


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


def _resolve_git_sha() -> str:
    for env_key in ("RENDER_GIT_COMMIT", "GIT_SHA", "VERCEL_GIT_COMMIT_SHA", "GITHUB_SHA"):
        val = os.environ.get(env_key, "").strip()
        if val and val.lower() != "unknown":
            return val
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[2]),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return "unknown"


def _resolve_build_time(startup_iso: str) -> str:
    val = os.environ.get("BUILD_TIME", "").strip()
    if val and val.lower() != "unknown":
        return val
    return startup_iso


def _select_replay_source(
    settings: Settings,
    *,
    health_provider: HealthProvider,
    fault_service: FaultService,
    inference_service: InferenceService,
    recovery_service: RecoveryService,
    reconstruction_service: ReconstructionService,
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
                inference_service=inference_service,
                recovery_service=recovery_service,
                reconstruction_service=reconstruction_service,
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
                inference_service=inference_service,
                recovery_service=recovery_service,
                reconstruction_service=reconstruction_service,
            )
        except FileNotFoundError:
            logger.warning("REPLAY_SOURCE=auto dataset files missing; falling back by TARANG_ENV")
    return DevFrameSource(settings.TARANG_ENV) if env_norm in DEV_ALLOWED_ENVS else None


def _apply_security_headers(response: Any, *, request_id: str) -> None:
    """Attach baseline defensive HTTP security headers and request correlation id."""
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; frame-ancestors 'none'; base-uri 'none'"
    )


def create_app(
    settings_override: Settings | None = None,
    *,
    health_provider: HealthProvider | None = None,
    fault_service: FaultService | None = None,
) -> FastAPI:
    """Construct and configure the hardened FastAPI application."""
    settings = settings_override or get_settings()
    configure_logging()
    _validate_model_dir(settings)
    cors_origins = settings.cors_origins_list

    engine = build_engine(settings.DATABASE_URL)
    init_db(engine)
    session_factory = make_session_factory(engine)
    repository = TarangRepository(
        session_factory,
        max_rows_per_session=settings.MAX_DB_ROWS_PER_SESSION,
    )

    active_health_provider = health_provider or build_default_health_provider(settings.MODEL_DIR)
    active_fault_service = fault_service or FaultService(repository=repository)
    inference_service = InferenceService.from_model_dir(settings.MODEL_DIR)
    recovery_service = RecoveryService()
    reconstruction_service = ReconstructionService.from_model_dir(settings.MODEL_DIR)
    startup_iso = datetime.now(UTC).isoformat()
    git_sha = _resolve_git_sha()
    build_time = _resolve_build_time(startup_iso)
    source = _select_replay_source(
        settings,
        health_provider=active_health_provider,
        fault_service=active_fault_service,
        inference_service=inference_service,
        recovery_service=recovery_service,
        reconstruction_service=reconstruction_service,
    )
    replay_service = ReplayService(
        source=source,
        repository=repository,
        health_provider=active_health_provider,
        fault_service=active_fault_service,
        recovery_service=recovery_service,
        reconstruction_service=reconstruction_service,
    )
    session_manager = SessionReplayManager(
        default_replay=replay_service,
        tarang_env=settings.TARANG_ENV,
        max_sessions=settings.MAX_REPLAY_SESSIONS,
        idle_ttl_s=settings.REPLAY_SESSION_IDLE_TTL_S,
    )
    rate_limiter = SlidingWindowRateLimiter(
        max_requests=settings.MUTATION_RATE_LIMIT_PER_MIN,
        window_seconds=60.0,
    )
    ws_manager = WebSocketConnectionManager(
        max_total=settings.WS_MAX_TOTAL,
        max_per_ip=settings.WS_MAX_PER_IP,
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

    docs_enabled = (not settings.is_prod) or settings.ENABLE_DOCS_IN_PROD
    application = FastAPI(
        title="TARANG API",
        description="When Sensors Fail, Intelligence Continues.",
        version=APP_VERSION,
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.state.engine = engine
    application.state.repository = repository
    application.state.health_provider = active_health_provider
    application.state.fault_service = active_fault_service
    application.state.replay_service = replay_service
    application.state.session_manager = session_manager
    application.state.rate_limiter = rate_limiter
    application.state.ws_manager = ws_manager

    @application.middleware("http")
    async def security_hardening_middleware(request: Request, call_next: Any):
        t0 = time.perf_counter()
        request_id = uuid4().hex[:12]
        request.state.request_id = request_id

        # Resolve / mint session identifier for concurrent visitor isolation
        raw_sid = (
            request.headers.get("x-session-id")
            or request.cookies.get(SESSION_COOKIE_NAME)
            or request.query_params.get("session_id")
        )
        minted_cookie: str | None = None
        if raw_sid is not None and str(raw_sid).strip():
            sid = str(raw_sid).strip()
            if not SESSION_ID_REGEX.fullmatch(sid):
                resp = JSONResponse(
                    status_code=422,
                    content=_error_payload("validation_error", "Invalid session identifier."),
                )
                _apply_security_headers(resp, request_id=request_id)
                return resp
        else:
            sid = uuid4().hex[:16]
            minted_cookie = sid
        request.state.session_id = sid

        # Enforce max request body size (default 16 KB)
        max_body = int(settings.MAX_REQUEST_BODY_BYTES)
        content_len = request.headers.get("content-length")
        if content_len is not None:
            try:
                if int(content_len) > max_body:
                    resp = JSONResponse(
                        status_code=413,
                        content=_error_payload(
                            "payload_too_large",
                            f"Request body exceeds {max_body} byte limit.",
                        ),
                    )
                    _apply_security_headers(resp, request_id=request_id)
                    return resp
            except ValueError:
                resp = JSONResponse(
                    status_code=400,
                    content=_error_payload("bad_request", "Invalid Content-Length header."),
                )
                _apply_security_headers(resp, request_id=request_id)
                return resp

        if request.method in {"POST", "PUT", "PATCH"}:
            body_bytes = await request.body()
            if len(body_bytes) > max_body:
                resp = JSONResponse(
                    status_code=413,
                    content=_error_payload(
                        "payload_too_large",
                        f"Request body exceeds {max_body} byte limit.",
                    ),
                )
                _apply_security_headers(resp, request_id=request_id)
                return resp

        # Session + IP rate limit on mutating endpoints (default 120/min; DEFECT-08)
        if request.method in _MUTATING_METHODS:
            client_ip = get_client_ip(request)
            rate_key = f"{sid}:{client_ip}"
            allowed, retry_after = rate_limiter.allow(rate_key)
            if allowed and minted_cookie is not None:
                anon_allowed, anon_retry = rate_limiter.allow(f"anon:{client_ip}")
                if not anon_allowed:
                    allowed, retry_after = False, anon_retry
            if not allowed:
                logger.warning(
                    "Rate limit exceeded key=%s path=%s request_id=%s",
                    rate_key,
                    request.url.path,
                    request_id,
                )
                resp = JSONResponse(
                    status_code=429,
                    content=_error_payload(
                        "rate_limited",
                        "Too many requests. Please wait before retrying.",
                    ),
                    headers={"Retry-After": str(retry_after)},
                )
                _apply_security_headers(resp, request_id=request_id)
                return resp

        try:
            response = await asyncio.wait_for(
                call_next(request),
                timeout=float(settings.HANDLER_TIMEOUT_S),
            )
        except TimeoutError:
            logger.error(
                "Request handler timed out path=%s request_id=%s",
                request.url.path,
                request_id,
            )
            resp = JSONResponse(
                status_code=504,
                content=_error_payload("handler_timeout", "Request timed out."),
            )
            _apply_security_headers(resp, request_id=request_id)
            return resp
        except Exception:
            logger.exception(
                "Unhandled middleware exception path=%s request_id=%s",
                request.url.path,
                request_id,
            )
            resp = JSONResponse(
                status_code=500,
                content=_error_payload("internal_error", "An internal server error occurred."),
            )
            _apply_security_headers(resp, request_id=request_id)
            return resp

        if minted_cookie is not None:
            response.set_cookie(
                SESSION_COOKIE_NAME,
                minted_cookie,
                httponly=True,
                samesite="lax",
                secure=settings.is_prod,
                path="/",
            )
        _apply_security_headers(response, request_id=request_id)
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.info(
            "HTTP request method=%s path=%s status=%s duration_ms=%.2f session_id=%s request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            sid,
            request_id,
        )
        return response

    # Registered last so CORS runs outermost and covers error responses as well.
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=bool(cors_origins),
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Session-ID"],
    )

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "unknown")
        safe_msg = sanitize_error_message(str(exc.detail), fallback="Request error.")
        logger.warning(
            "HTTP error status=%s path=%s request_id=%s detail=%s",
            exc.status_code,
            request.url.path,
            request_id,
            exc.detail,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(_http_code_slug(exc.status_code), safe_msg),
            headers={"X-Request-ID": request_id},
        )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "unknown")
        parts: list[str] = []
        for err in exc.errors()[:5]:
            loc = ".".join(str(p) for p in err.get("loc", ()))
            msg = err.get("msg", "invalid value")
            parts.append(f"{loc}: {msg}" if loc else str(msg))
        safe_msg = sanitize_error_message("; ".join(parts), fallback="Invalid request input.")
        logger.warning(
            "Validation error path=%s request_id=%s errors=%s",
            request.url.path,
            request_id,
            exc.errors(),
        )
        return JSONResponse(
            status_code=422,
            content=_error_payload("validation_error", safe_msg),
            headers={"X-Request-ID": request_id},
        )

    @application.exception_handler(RuntimeError)
    async def runtime_exception_handler(request: Request, exc: RuntimeError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "unknown")
        logger.error(
            "Runtime error path=%s request_id=%s err=%s",
            request.url.path,
            request_id,
            exc,
        )
        safe_msg = sanitize_error_message(
            str(exc),
            fallback="Replay source is unavailable in this environment.",
        )
        return JSONResponse(
            status_code=503,
            content=_error_payload("replay_source_unavailable", safe_msg),
            headers={"X-Request-ID": request_id},
        )

    @application.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "unknown")
        logger.exception(
            "Unhandled server exception path=%s request_id=%s err=%s",
            request.url.path,
            request_id,
            exc,
        )
        return JSONResponse(
            status_code=500,
            content=_error_payload("internal_error", "An internal server error occurred."),
            headers={"X-Request-ID": request_id},
        )

    @application.get("/health", dependencies=[Depends(no_extra_query)])
    def health() -> dict[str, Any]:
        """Return service health and model readiness status (cheap: no DB/disk/inference)."""
        return {
            "status": "ok",
            "version": APP_VERSION,
            "model_loaded": (
                isinstance(active_health_provider, SignalDNAHealthProvider)
                or inference_service.model_loaded
            ),
        }

    @application.get("/version", dependencies=[Depends(no_extra_query)])
    def version_info() -> dict[str, Any]:
        """Return git SHA, build timestamp, fusion model version, and reconstruction method."""
        return {
            "version": APP_VERSION,
            "git_sha": git_sha,
            "build_time": build_time,
            "model_version": inference_service.model_version,
            "reconstruction_method": reconstruction_service.runtime_method,
        }

    application.include_router(machines.router)
    application.include_router(runs.router)
    application.include_router(replay.router)
    application.include_router(sensors.router)
    application.include_router(failures.router)
    application.include_router(fusion.router)
    application.include_router(trust.router)
    application.include_router(experiments.router)
    application.include_router(recovery.router)
    application.include_router(reconstruction.router)
    application.include_router(events.router)
    application.include_router(stubs.router)
    application.include_router(stream.router)

    return application


app = create_app()
