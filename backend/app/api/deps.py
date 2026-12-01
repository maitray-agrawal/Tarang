from __future__ import annotations

from fastapi import Request, WebSocket

from app.services.faults import FaultService
from app.services.health import HealthProvider
from app.services.replay import ReplayService


def get_replay_service(request: Request) -> ReplayService:
    """Retrieve the active ReplayService from FastAPI application state."""
    return request.app.state.replay_service


def get_health_provider(request: Request) -> HealthProvider:
    """Retrieve the active injectable HealthProvider from FastAPI application state."""
    return request.app.state.health_provider


def get_fault_service(request: Request) -> FaultService:
    """Retrieve the active FaultService from FastAPI application state."""
    return request.app.state.fault_service


def get_ws_replay_service(websocket: WebSocket) -> ReplayService:
    """Retrieve the active ReplayService from WebSocket application state."""
    return websocket.app.state.replay_service
