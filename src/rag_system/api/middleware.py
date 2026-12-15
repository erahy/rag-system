"""Request ids, the per-request log line, and the last-resort 500 response."""

import logging
import re
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from rag_system.api.errors import error_response
from rag_system.observability import request_id_var

REQUEST_ID_HEADER = "X-Request-ID"
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")

logger = logging.getLogger("rag_system.api.requests")


def _request_id(scope: Scope) -> str:
    """The caller's request id when it is short and plain, else a new one."""
    given = Headers(scope=scope).get(REQUEST_ID_HEADER)
    if given is not None and _VALID_REQUEST_ID.fullmatch(given):
        return given
    return uuid.uuid4().hex


class RequestContextMiddleware:
    """Gives every request an id, returns it in a header, and logs one line when it ends.

    Endpoints add fields to that line through ``request.state.log_fields``. An exception no
    handler claimed is logged with its traceback and answered with a generic 500, here rather
    than in Starlette's outermost layer so that the response and the log keep the request id.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        request_id = _request_id(scope)
        log_fields: dict[str, object] = {}
        scope.setdefault("state", {})["log_fields"] = log_fields
        status: int | None = None

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        token = request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            try:
                await self._app(scope, receive, send_with_id)
            except Exception:
                logger.exception("unhandled error")
                if status is not None:
                    raise  # Headers are already out; the server has to abort the response.
                response = error_response(500, "internal_error", "Unexpected server error.")
                await response(scope, receive, send_with_id)
        finally:
            fields = {
                **log_fields,
                "method": scope["method"],
                "path": scope["path"],
                "status": status,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            }
            logger.info("request", extra={"fields": fields})
            request_id_var.reset(token)
