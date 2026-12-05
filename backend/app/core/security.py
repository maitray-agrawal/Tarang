"""Security utilities: strict regexes, rate limiting, WS caps, query guards, sanitization."""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict, deque
from typing import Any

from fastapi import HTTPException, Request
from starlette.requests import HTTPConnection

RUN_ID_PATTERN = r"^[A-Za-z0-9_-]{1,40}$"
RUN_ID_REGEX = re.compile(RUN_ID_PATTERN)
SESSION_ID_REGEX = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SLUG_ID_REGEX = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")

ALLOWED_FAULT_SEVERITIES: tuple[float, ...] = (0.5, 1.0)
SESSION_COOKIE_NAME = "tarang_session"

BENIGN_TRACKING_QUERY_PARAMS: frozenset[str] = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "utm_id",
        "fbclid",
        "gclid",
    }
)
_SAFE_TRACKING_METHODS = frozenset({"GET", "HEAD"})
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

_PATH_LEAK_RE = re.compile(
    r"(?:[A-Za-z]:\\[^\s'\"]+)|(?:/(?:app|tmp|usr|etc|var|home|Users|root|opt)/[^\s'\"]*)"
)
_SECRET_LEAK_RE = re.compile(
    r"(?:sqlite:///[^\s'\"]+|postgresql://[^\s'\"]+|DATABASE_URL|HF_TOKEN|VERCEL_TOKEN)",
    re.IGNORECASE,
)


def get_client_ip(conn: HTTPConnection) -> str:
    """Resolve client IP safely from rightmost proxy hop for rate limits & WS caps."""
    raw_xff = conn.headers.get("x-forwarded-for", "")
    if raw_xff:
        hops = [h.strip() for h in raw_xff.split(",") if h.strip()]
        if hops and re.fullmatch(r"[A-Za-z0-9_.:-]{1,64}", hops[-1]):
            return hops[-1]
    if conn.client is not None and conn.client.host:
        return str(conn.client.host)[:64]
    return "local"


def validate_slug_id(value: str, *, field_name: str = "id") -> str:
    """Ensure path identifiers contain no traversal chars or oversized payloads."""
    if not SLUG_ID_REGEX.fullmatch(value):
        raise HTTPException(
            status_code=422,
            detail=f"Invalid {field_name} format.",
        )
    return value


def forbid_unknown_query_params(
    request: Request,
    *,
    allowed: frozenset[str] = frozenset(),
) -> None:
    """Enforce extra=forbid on query parameters while permitting safe GET referral tags."""
    keys = set(request.query_params.keys())
    allow_tracking = request.method.upper() in _SAFE_TRACKING_METHODS
    permitted = (
        set(allowed)
        | {"session_id"}
        | (BENIGN_TRACKING_QUERY_PARAMS if allow_tracking else set())
    )
    extra = keys - permitted
    if extra:
        raise HTTPException(
            status_code=422,
            detail=f"Unexpected query parameter(s): {', '.join(sorted(extra))}.",
        )
    if allow_tracking:
        for key in keys & BENIGN_TRACKING_QUERY_PARAMS:
            val = request.query_params.get(key, "")
            if len(val) > 256 or _CONTROL_CHARS_RE.search(val):
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid query parameter value for '{key}'.",
                )


def sanitize_error_message(message: str, *, fallback: str = "Invalid request.") -> str:
    """Strip stack traces, filesystem paths, and env/secret tokens from error details."""
    clean = " ".join(str(message).splitlines()).strip()
    if "traceback (most recent call last)" in clean.lower():
        return fallback
    clean = _PATH_LEAK_RE.sub("[redacted-path]", clean)
    clean = _SECRET_LEAK_RE.sub("[redacted]", clean)
    return clean[:240] if clean else fallback


class SlidingWindowRateLimiter:
    """Bounded in-memory per-IP sliding-window rate limiter (default 30 req / 60 s)."""

    def __init__(
        self,
        *,
        max_requests: int = 30,
        window_seconds: float = 60.0,
        max_tracked_ips: int = 2048,
    ) -> None:
        self._max_requests = max(1, int(max_requests))
        self._window_s = max(1.0, float(window_seconds))
        self._max_ips = max(16, int(max_tracked_ips))
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def allow(self, ip: str, *, now: float | None = None) -> tuple[bool, int]:
        """Record request if allowed; return (allowed, retry_after_seconds)."""
        ts = time.monotonic() if now is None else now
        cutoff = ts - self._window_s
        with self._lock:
            bucket = self._hits.get(ip)
            if bucket is None:
                if len(self._hits) >= self._max_ips:
                    self._hits.popitem(last=False)
                bucket = deque()
                self._hits[ip] = bucket
            else:
                self._hits.move_to_end(ip)

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self._max_requests:
                retry_after = max(1, int(self._window_s - (ts - bucket[0])) + 1)
                return False, retry_after

            bucket.append(ts)
            return True, 0


class WebSocketConnectionManager:
    """Enforces global (20) and per-IP (3) WebSocket connection caps."""

    def __init__(self, *, max_total: int = 20, max_per_ip: int = 3) -> None:
        self._max_total = max(1, int(max_total))
        self._max_per_ip = max(1, int(max_per_ip))
        self._total = 0
        self._by_ip: dict[str, int] = {}
        self._lock = threading.Lock()

    def try_acquire(self, ip: str) -> tuple[bool, str]:
        """Attempt to reserve a WebSocket slot for `ip`."""
        with self._lock:
            if self._total >= self._max_total:
                return False, "Server WebSocket capacity reached."
            ip_count = self._by_ip.get(ip, 0)
            if ip_count >= self._max_per_ip:
                return False, "Per-IP WebSocket connection limit reached."
            self._total += 1
            self._by_ip[ip] = ip_count + 1
            return True, ""

    def release(self, ip: str) -> None:
        """Release a previously reserved WebSocket slot."""
        with self._lock:
            self._total = max(0, self._total - 1)
            cnt = self._by_ip.get(ip, 0)
            if cnt <= 1:
                self._by_ip.pop(ip, None)
            else:
                self._by_ip[ip] = cnt - 1

    def snapshot(self) -> dict[str, Any]:
        """Return active WebSocket counts for diagnostics/tests."""
        with self._lock:
            return {"total": self._total, "by_ip": dict(self._by_ip)}
