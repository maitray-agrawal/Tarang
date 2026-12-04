"""FastAPI dependency helpers for session-isolated services & query guards."""

from __future__ import annotations

from fastapi import HTTPException, Request, WebSocket

from app.core.security import SESSION_COOKIE_NAME, SESSION_ID_REGEX, forbid_unknown_query_params
from app.services.faults import FaultService
from app.services.health import HealthProvider
from app.services.recovery import RecoveryService
from app.services.replay import ReplayService, SessionReplayManager


def resolve_session_id(conn: Request | WebSocket) -> str:
    """Resolve and validate per-visitor session_id from header, cookie, or query."""
    state_sid = getattr(conn.state, "session_id", None)
    if isinstance(state_sid, str) and state_sid:
        return state_sid

    candidate = (
        conn.headers.get("x-session-id")
        or conn.cookies.get(SESSION_COOKIE_NAME)
        or conn.query_params.get("session_id")
    )
    if candidate is None or not str(candidate).strip():
        return "default"

    sid = str(candidate).strip()
    if not SESSION_ID_REGEX.fullmatch(sid):
        raise HTTPException(status_code=422, detail="Invalid session identifier.")
    return sid


def get_replay_service(request: Request) -> ReplayService:
    """Retrieve the session-isolated ReplayService."""
    mgr: SessionReplayManager | None = getattr(request.app.state, "session_manager", None)
    if mgr is None:
        return request.app.state.replay_service
    return mgr.get_session(resolve_session_id(request))


def get_health_provider(request: Request) -> HealthProvider:
    """Retrieve the active injectable HealthProvider from FastAPI application state."""
    return request.app.state.health_provider


def get_fault_service(request: Request) -> FaultService:
    """Retrieve the session-isolated FaultService."""
    return get_replay_service(request).fault_service


def get_recovery_service(request: Request) -> RecoveryService:
    """Retrieve the session-isolated RecoveryService."""
    return get_replay_service(request).recovery_service


def get_ws_replay_service(websocket: WebSocket) -> ReplayService:
    """Retrieve the session-isolated ReplayService for a WebSocket client."""
    mgr: SessionReplayManager | None = getattr(websocket.app.state, "session_manager", None)
    if mgr is None:
        return websocket.app.state.replay_service
    return mgr.get_session(resolve_session_id(websocket))


def no_extra_query(request: Request) -> None:
    """Reject any unknown query parameter on no-arg endpoints."""
    forbid_unknown_query_params(request, allowed=frozenset())
