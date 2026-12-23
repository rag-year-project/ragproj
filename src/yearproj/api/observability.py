"""Безопасная диагностика HTTP и RAG без журналирования пользовательских данных."""

import logging
from time import perf_counter
from uuid import uuid4

from fastapi import Request, Response
from starlette.middleware.base import RequestResponseEndpoint
from starlette.routing import Route

# Uvicorn already configures this logger family at INFO, including in the demo.
# Do not install global handlers or change the logging configuration on import.
logger = logging.getLogger("uvicorn.error.yearproj")


def _route(request: Request) -> str:
    # The route template is safe to log; a raw URL may contain user data.
    route = request.scope.get("route")
    return route.path if isinstance(route, Route) else "<unmatched>"


async def trace_request(
    request: Request, call_next: RequestResponseEndpoint
) -> Response:
    """Assign a new ID at the server, log metadata, and attach it to the response."""
    request_id = uuid4().hex
    request.state.request_id = request_id
    started = perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        # Exception messages can carry input data, DB connection URLs or secrets.
        logger.error(
            "http_request request_id=%s method=%s route=%s status_code=500 "
            "duration_ms=%.2f error_type=%s",
            request_id,
            request.method,
            _route(request),
            (perf_counter() - started) * 1000,
            type(exc).__name__,
        )
        raise

    response.headers["X-Request-ID"] = request_id
    logger.log(
        logging.WARNING if response.status_code >= 500 else logging.INFO,
        "http_request request_id=%s method=%s route=%s status_code=%d duration_ms=%.2f",
        request_id,
        request.method,
        _route(request),
        response.status_code,
        (perf_counter() - started) * 1000,
    )
    return response
