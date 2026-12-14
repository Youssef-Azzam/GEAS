from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict, deque
from typing import Any

from .config import AdvisorySettings


def install_security(app: Any, settings: AdvisorySettings) -> None:
    from fastapi import Request
    from fastapi.responses import JSONResponse

    request_times: OrderedDict[str, deque[float]] = OrderedDict()

    @app.middleware("http")
    async def advisory_security_middleware(request: Request, call_next):
        content_length = int(request.headers.get("content-length") or "0")
        if content_length > settings.max_request_bytes:
            return JSONResponse(status_code=413, content={"detail": {"error_code": "REQUEST_TOO_LARGE"}})
        if request.method in {"POST", "PUT", "PATCH"}:
            content_type = request.headers.get("content-type", "")
            if content_type and "application/json" not in content_type:
                return JSONResponse(status_code=415, content={"detail": {"error_code": "UNSUPPORTED_CONTENT_TYPE"}})
        auth_required = bool(settings.api_key or settings.api_key_hash) and request.url.path != "/health"
        supplied = request.headers.get("x-api-key")
        if auth_required:
            if not supplied or not _api_key_matches(supplied, settings):
                return JSONResponse(status_code=401, content={"detail": {"error_code": "API_KEY_REQUIRED"}})
        client_key = _rate_limit_key(request, supplied if auth_required else None)
        _prune_rate_limiters(request_times)
        window = request_times.setdefault(client_key, deque())
        request_times.move_to_end(client_key)
        if _rate_limited(window, settings.rate_limit_per_minute):
            return JSONResponse(status_code=429, content={"detail": {"error_code": "RATE_LIMITED"}})
        return await call_next(request)


def contains_local_path(payload: object) -> bool:
    text = str(payload)
    return ":\\" in text or "/Users/" in text or "/home/" in text


def redact_payload(payload: object) -> object:
    if isinstance(payload, dict):
        redacted: dict[str, object] = {}
        for key, value in payload.items():
            normalized = str(key).lower()
            if any(token in normalized for token in ("api_key", "token", "secret", "password", "authorization")):
                redacted[str(key)] = "[REDACTED]"
            else:
                redacted[str(key)] = redact_payload(value)
        return redacted
    if isinstance(payload, list):
        return [redact_payload(value) for value in payload]
    if isinstance(payload, tuple):
        return [redact_payload(value) for value in payload]
    if isinstance(payload, str) and _looks_like_local_path(payload):
        return "[REDACTED]"
    return payload


def _looks_like_local_path(value: str) -> bool:
    return bool(
        re.search(r"^[A-Za-z]:[\\/]", value)
        or value.startswith("/Users/")
        or value.startswith("/home/")
        or value.startswith("/workspace/")
    )


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def _api_key_matches(supplied: str, settings: AdvisorySettings) -> bool:
    if settings.api_key and supplied == settings.api_key:
        return True
    return bool(settings.api_key_hash and hash_api_key(supplied) == settings.api_key_hash)


def _rate_limit_key(request: Any, authenticated_key: str | None) -> str:
    if authenticated_key:
        return f"api:{hash_api_key(authenticated_key)[:16]}"
    host = getattr(getattr(request, "client", None), "host", None)
    return f"ip:{host or 'unknown'}"


def _prune_rate_limiters(request_times: OrderedDict[str, deque[float]], max_clients: int = 10_000) -> None:
    now = time.monotonic()
    expired = [key for key, window in request_times.items() if not window or now - window[-1] > 60.0]
    for key in expired:
        request_times.pop(key, None)
    while len(request_times) > max_clients:
        request_times.popitem(last=False)


def _rate_limited(window: deque[float], limit_per_minute: int) -> bool:
    now = time.monotonic()
    while window and now - window[0] > 60.0:
        window.popleft()
    if len(window) >= limit_per_minute:
        return True
    window.append(now)
    return False
