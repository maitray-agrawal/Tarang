from __future__ import annotations

from fastapi import Request, WebSocket

from app.services.replay import ReplayService


def get_replay_service(request: Request) -> ReplayService:
    """Retrieve the active ReplayService from FastAPI application state."""
    return request.app.state.replay_service


def get_ws_replay_service(websocket: WebSocket) -> ReplayService:
    """Retrieve the active ReplayService from WebSocket application state."""
    return websocket.app.state.replay_service
