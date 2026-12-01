from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.api.deps import get_ws_replay_service

logger = logging.getLogger(__name__)
router = APIRouter(tags=["stream"])


@router.websocket("/ws/stream")
async def stream_frames(websocket: WebSocket) -> None:
    """Push serialized StreamFrames at replay rate and accept ping heartbeats."""
    replay = get_ws_replay_service(websocket)
    try:
        initial = replay.current_frame()
    except RuntimeError as exc:
        await websocket.accept()
        await websocket.close(code=1011, reason=str(exc)[:120])
        return

    await websocket.accept()
    try:
        await websocket.send_text(initial.model_dump_json())
        while True:
            try:
                raw_msg = await asyncio.wait_for(
                    websocket.receive_text(),
                    timeout=replay.interval_seconds,
                )
                try:
                    parsed = json.loads(raw_msg)
                    if isinstance(parsed, dict) and parsed.get("op") == "ping":
                        logger.debug("Received WS ping heartbeat")
                except json.JSONDecodeError:
                    logger.debug("Ignored non-JSON WS client frame")
            except TimeoutError:
                pass

            if replay.is_running:
                frame = replay.step_frame()
                await websocket.send_text(frame.model_dump_json())
            else:
                await asyncio.sleep(0.05)
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected from /ws/stream")
