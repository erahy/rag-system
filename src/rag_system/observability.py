"""Structured logging: one JSON object per line, tagged with the current request id.

Attach fields to a record with ``logger.info("message", extra={"fields": {...}})``.
"""

import json
import logging
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import TextIO

request_id_var: ContextVar[str | None] = ContextVar("rag_request_id", default=None)
"""Set for the duration of one API request; every log line written meanwhile carries it."""


class JsonFormatter(logging.Formatter):
    """Formats a record as one JSON object. The standard keys win over same-named fields."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, object] = {}
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            entry.update(fields)
        timestamp = datetime.fromtimestamp(record.created, UTC)
        entry.update(
            timestamp=timestamp.isoformat(timespec="milliseconds"),
            level=record.levelname.lower(),
            logger=record.name,
            message=record.getMessage(),
        )
        request_id = request_id_var.get()
        if request_id is not None:
            entry["request_id"] = request_id
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_json_logging(stream: TextIO | None = None, level: int = logging.INFO) -> None:
    """Send all logging to ``stream`` (default stderr) as JSON lines, replacing root handlers."""
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)
    # httpx logs every request at INFO; the clients here already log what matters.
    logging.getLogger("httpx").setLevel(logging.WARNING)
