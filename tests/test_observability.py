import io
import json
import logging
from collections.abc import Iterator

import pytest

from rag_system.observability import configure_json_logging, request_id_var


@pytest.fixture
def stream() -> Iterator[io.StringIO]:
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    httpx_level = logging.getLogger("httpx").level
    root.handlers = []  # Detached, not closed: pytest's own capture handlers come back below.
    output = io.StringIO()
    configure_json_logging(output)
    yield output
    root.handlers = handlers
    root.setLevel(level)
    logging.getLogger("httpx").setLevel(httpx_level)


def entries(stream: io.StringIO) -> list[dict[str, object]]:
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def test_one_json_object_per_record_with_fields(stream: io.StringIO) -> None:
    logger = logging.getLogger("rag_system.test")
    logger.info("two\nlines %d", 1, extra={"fields": {"hits": 3, "level": "spoofed"}})
    logger.debug("below the level")

    (entry,) = entries(stream)
    assert str(entry.pop("timestamp")).endswith("+00:00")
    assert entry == {
        "level": "info",
        "logger": "rag_system.test",
        "message": "two\nlines 1",
        "hits": 3,
    }


def test_request_id_and_traceback_are_included(stream: io.StringIO) -> None:
    logger = logging.getLogger("rag_system.test")
    token = request_id_var.set("req-1")
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        logger.exception("failed")
    finally:
        request_id_var.reset(token)

    (entry,) = entries(stream)
    assert entry["request_id"] == "req-1"
    assert "RuntimeError: boom" in str(entry["exception"])


def test_httpx_request_lines_are_silenced(stream: io.StringIO) -> None:
    logging.getLogger("httpx").info("HTTP Request: POST http://internal/v1")
    assert entries(stream) == []
