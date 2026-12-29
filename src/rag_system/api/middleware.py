"""Request ids, one log line and metric per request, the last-resort 500, and the body limit."""

import logging
import re
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from rag_system.api.errors import error_response
from rag_system.api.metrics import ServiceMetrics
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
    """Gives every request an id, returns it in a header, and logs and counts it when it ends.

    Endpoints add fields to that line through ``request.state.log_fields``. An exception no
    handler claimed is logged with its traceback and answered with a generic 500, here rather
    than in Starlette's outermost layer so that the response and the log keep the request id.
    """

    def __init__(self, app: ASGIApp, *, metrics: ServiceMetrics) -> None:
        self._app = app
        self._metrics = metrics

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
            seconds = time.perf_counter() - started
            self._metrics.observe_request(scope, status, seconds)
            fields = {
                **log_fields,
                "method": scope["method"],
                "path": scope["path"],
                "status": status,
                "duration_ms": round(seconds * 1000, 1),
            }
            logger.info("request", extra={"fields": fields})
            request_id_var.reset(token)


class BodyLimitMiddleware:
    """Answers 413 to a request body larger than ``max_bytes``, before any endpoint sees it.

    A too large ``Content-Length`` is refused without reading the body. The bytes that arrive are
    counted as well, because a chunked request declares no length. The body is held here until it
    is complete, which costs at most ``max_bytes`` plus the last chunk per request.
    """

    def __init__(self, app: ASGIApp, *, max_bytes: int) -> None:
        self._app = app
        self._max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        declared = Headers(scope=scope).get("content-length", "")
        if declared.isdecimal() and int(declared) > self._max_bytes:
            await self._refuse(scope, receive, send)
            return

        held: list[Message] = []
        size = 0
        while True:
            message = await receive()
            held.append(message)
            size += len(message.get("body", b""))
            if size > self._max_bytes:
                await self._refuse(scope, receive, send)
                return
            if not message.get("more_body", False):  # Also ends on a disconnect.
                break
        replay = iter(held)

        async def receive_held() -> Message:
            message = next(replay, None)
            return message if message is not None else await receive()

        await self._app(scope, receive_held, send)

    async def _refuse(self, scope: Scope, receive: Receive, send: Send) -> None:
        # The rest of the body is not read, so the connection cannot be used again.
        response = error_response(
            413,
            "request_too_large",
            f"The request body is larger than {self._max_bytes} bytes.",
            headers={"Connection": "close"},
        )
        await response(scope, receive, send)
