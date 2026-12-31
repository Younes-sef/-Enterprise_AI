"""HTTP middleware, request correlation, unified JSON error handling, and rate limiting."""
from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from typing import Any, Deque, Dict, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from ragflow.config import Settings
from ragflow.runtime import RuntimeClosedError

_STATUS_TO_CODE = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    409: "conflict",
    413: "payload_too_large",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    503: "service_unavailable",
}


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-key sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, int]:
        """Record request if allowed; return (allowed, retry_after_seconds)."""
        if self.max_requests <= 0:
            return True, 0

        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after

            bucket.append(now)
            return True, 0


def _error_payload(status_code: int, message: str, request_id: str) -> Dict[str, Any]:
    return {
        "error": {
            "code": _STATUS_TO_CODE.get(status_code, "http_error"),
            "message": message,
            "request_id": request_id,
        },
        "detail": message,
    }


def _get_request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or request.headers.get("X-Request-ID") or "unknown"


def install_middleware_and_handlers(application: FastAPI, cfg: Settings) -> None:
    """Register CORS, request-ID logging middleware, and unified JSON exception handlers."""
    if cfg.cors_origins_list:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_origins_list,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @application.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = request_id
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            duration_ms = round((time.perf_counter() - t0) * 1000, 2)
            logger.exception(f"Unhandled API error ({duration_ms}ms) [req={request_id}]: {exc}")
            return JSONResponse(
                status_code=500,
                content=_error_payload(500, "Internal server error.", request_id),
                headers={"X-Request-ID": request_id},
            )
        duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            f"HTTP {request.method} {request.url.path} -> {response.status_code} "
            f"({duration_ms}ms) [req={request_id}]"
        )
        return response

    @application.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        req_id = _get_request_id(request)
        msg = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        headers: Optional[Dict[str, str]] = dict(exc.headers) if exc.headers else None
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(exc.status_code, msg, req_id),
            headers=headers,
        )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        req_id = _get_request_id(request)
        errors = exc.errors()
        first_msg = errors[0].get("msg", "Invalid request payload.") if errors else "Invalid request payload."
        return JSONResponse(
            status_code=422,
            content=_error_payload(422, first_msg, req_id),
        )

    @application.exception_handler(RuntimeClosedError)
    async def runtime_closed_handler(request: Request, exc: RuntimeClosedError) -> JSONResponse:
        req_id = _get_request_id(request)
        return JSONResponse(
            status_code=503,
            content=_error_payload(503, str(exc), req_id),
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        req_id = _get_request_id(request)
        logger.exception(f"Unhandled API error [req={req_id}]: {exc}")
        return JSONResponse(
            status_code=500,
            content=_error_payload(500, "Internal server error.", req_id),
        )
