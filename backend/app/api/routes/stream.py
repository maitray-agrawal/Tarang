from __future__ import annotations

import asyncio
import json
import logging
import time

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from app.api.deps import get_ws_replay_service
from app.core.security import WebSocketConnectionManager, get_client_ip

logger = logging.getLogger(__name__)
router = APIRouter(tags=["stream"])


@router.websocket("/ws/stream")
async def stream_frames(websocket: WebSocket) -> None:
    """Push serialized StreamFrames with connection caps, 1 KB limit, idle timeout, and drop."""
    settings = websocket.app.state.settings
    ws_mgr: WebSocketConnectionManager = websocket.app.state.ws_manager
    client_ip = get_client_ip(websocket)

    allowed, reject_reason = ws_mgr.try_acquire(client_ip)
    if not allowed:
        await websocket.accept()
        await websocket.close(code=1008, reason=reject_reason[:120])
        return

    try:
        try:
            replay = get_ws_replay_service(websocket)
            initial = replay.refresh_current_frame()
        except (HTTPException, RuntimeError) as exc:
            await websocket.accept()
            reason = exc.detail if isinstance(exc, HTTPException) else "Replay unavailable"
            close_code = 1008 if isinstance(exc, HTTPException) else 1011
            await websocket.close(code=close_code, reason=str(reason)[:120])
            return

        await websocket.accept()
        last_activity = time.monotonic()
        max_msg_bytes = int(settings.WS_MAX_MESSAGE_BYTES)
        idle_timeout_s = float(settings.WS_IDLE_TIMEOUT_S)
        send_timeout_s = float(settings.WS_SEND_TIMEOUT_S)

        async def _send_drop_on_slow(payload: str) -> None:
            try:
                await asyncio.wait_for(websocket.send_text(payload), timeout=send_timeout_s)
            except TimeoutError:
                # Slow client: drop frame instead of queuing/growing buffers
                logger.warning("Dropped WS frame for slow client ip=%s", client_ip)

        await _send_drop_on_slow(initial.model_dump_json())

        while True:
            wait_s = replay.interval_seconds if replay.is_running else min(0.25, idle_timeout_s)
            try:
                msg = await asyncio.wait_for(websocket.receive(), timeout=wait_s)
                if msg.get("type") == "websocket.disconnect":
                    logger.info("WebSocket client disconnected from /ws/stream")
                    return
                if msg.get("bytes") is not None:
                    await websocket.close(code=1003, reason="Binary frames are not supported.")
                    return
                raw_msg = str(msg.get("text") or "")
                if len(raw_msg.encode("utf-8")) > max_msg_bytes:
                    await websocket.close(code=1009, reason="Inbound message exceeds 1 KB limit.")
                    return
                last_activity = time.monotonic()
                try:
                    parsed = json.loads(raw_msg)
                    if isinstance(parsed, dict) and parsed.get("op") == "ping":
                        if parsed.get("reply") is True:
                            await _send_drop_on_slow('{"op":"pong"}')
                except json.JSONDecodeError:
                    logger.debug("Ignored malformed JSON WS frame")
            except TimeoutError:
                pass

            if time.monotonic() - last_activity > idle_timeout_s and not replay.is_running:
                await websocket.close(code=1000, reason="WebSocket idle timeout reached.")
                return

            if replay.is_running:
                frame = replay.step_frame()
                await _send_drop_on_slow(frame.model_dump_json())
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected from /ws/stream")
    finally:
        ws_mgr.release(client_ip)
