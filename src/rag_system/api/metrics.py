"""Service metrics in the Prometheus text format, served by ``GET /metrics``.

Three families, all counted since the process started:

- ``rag_http_request_duration_seconds`` (summary): requests by method, route and status;
- ``rag_stage_duration_seconds`` (summary): retrieval (reranking included) and generation calls,
  by whether they raised;
- ``rag_answers_total`` (counter): ``/ask`` answers by whether they cite their context.

Every label value comes from a fixed set, never from the request: an unknown path is
``unmatched`` and an unknown method ``other``. So nobody can grow the output by sending odd
requests, and no question, filter or document name can appear in it.
"""

import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Final, Literal

from starlette.types import Scope

from rag_system.generation import Answer, ChatMessage, ChatModel
from rag_system.retrieval.base import Retriever
from rag_system.storage.base import MetadataFilter, SearchHit

CONTENT_TYPE: Final = "text/plain; version=0.0.4; charset=utf-8"

_METHODS: Final = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})

type Stage = Literal["retrieval", "generation"]
type Labels = tuple[tuple[str, str], ...]


class ServiceMetrics:
    """Counts and duration sums of one app. Safe to update from its worker threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: dict[Labels, tuple[int, float]] = {}
        self._stages: dict[Labels, tuple[int, float]] = {}
        self._answers: dict[Labels, int] = {}

    def observe_request(self, scope: Scope, status: int | None, seconds: float) -> None:
        """Count one finished request; ``status`` is ``None`` when no response was started."""
        labels = (
            ("method", scope["method"] if scope["method"] in _METHODS else "other"),
            ("route", _route(scope)),
            ("status", str(status) if status is not None else "none"),
        )
        with self._lock:
            _add(self._requests, labels, seconds)

    @contextmanager
    def time_stage(self, stage: Stage) -> Iterator[None]:
        """Count the block as one call of ``stage``, also when it raises."""
        outcome = "error"
        started = time.perf_counter()
        try:
            yield
            outcome = "ok"
        finally:
            seconds = time.perf_counter() - started
            with self._lock:
                _add(self._stages, (("stage", stage), ("outcome", outcome)), seconds)

    def count_answer(self, answer: Answer) -> None:
        if answer.declined:
            result = "declined"
        elif answer.uncited:
            result = "uncited"
        else:
            result = "cited"
        labels = (("result", result),)
        with self._lock:
            self._answers[labels] = self._answers.get(labels, 0) + 1

    def render(self) -> str:
        """All families in the Prometheus text format, series in a stable order."""
        with self._lock:
            requests, stages = dict(self._requests), dict(self._stages)
            answers = dict(self._answers)
        lines = [
            *_summary(
                "rag_http_request_duration_seconds",
                "HTTP requests by method, route and response status.",
                requests,
            ),
            *_summary(
                "rag_stage_duration_seconds",
                "Pipeline calls by stage (retrieval includes reranking) and outcome.",
                stages,
            ),
            *_header("rag_answers_total", "Answers by whether they cite their context.", "counter"),
            *(f"rag_answers_total{_braces(key)} {n}" for key, n in sorted(answers.items())),
        ]
        return "\n".join(lines) + "\n"


class TimedRetriever:
    """A :class:`Retriever` that reports its calls as the ``retrieval`` stage."""

    def __init__(self, retriever: Retriever, metrics: ServiceMetrics) -> None:
        self._retriever = retriever
        self._metrics = metrics

    @property
    def name(self) -> str:
        return self._retriever.name

    def retrieve(self, query: str, k: int, where: MetadataFilter | None = None) -> list[SearchHit]:
        with self._metrics.time_stage("retrieval"):
            return self._retriever.retrieve(query, k, where)


class TimedChatModel:
    """A :class:`ChatModel` that reports its calls as the ``generation`` stage."""

    def __init__(self, model: ChatModel, metrics: ServiceMetrics) -> None:
        self._model = model
        self._metrics = metrics

    @property
    def model_name(self) -> str:
        return self._model.model_name

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        with self._metrics.time_stage("generation"):
            return self._model.complete(messages)


def _route(scope: Scope) -> str:
    """The request's path if the app has a route for it, else ``unmatched``.

    Looked up in the app's routes instead of read from the matched route, because a request
    refused by a middleware never reaches the router. No route here has path parameters.
    """
    path: str = scope["path"]
    known = {getattr(route, "path", None) for route in scope["app"].routes}
    return path if path in known else "unmatched"


def _add(series: dict[Labels, tuple[int, float]], labels: Labels, seconds: float) -> None:
    count, total = series.get(labels, (0, 0.0))
    series[labels] = (count + 1, total + seconds)


def _summary(name: str, text: str, series: dict[Labels, tuple[int, float]]) -> Iterator[str]:
    yield from _header(name, text, "summary")
    for labels, (count, total) in sorted(series.items()):
        yield f"{name}_sum{_braces(labels)} {total:.6f}"
        yield f"{name}_count{_braces(labels)} {count}"


def _header(name: str, text: str, kind: str) -> tuple[str, str]:
    return f"# HELP {name} {text}", f"# TYPE {name} {kind}"


def _braces(labels: Labels) -> str:
    # No escaping: every value comes from a fixed set without quotes or backslashes.
    return "{" + ",".join(f'{key}="{value}"' for key, value in labels) + "}"
