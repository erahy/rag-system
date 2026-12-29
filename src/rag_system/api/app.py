"""The FastAPI application over one prepared index: search, cited answers, health, metrics."""

from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse

from rag_system.api.errors import ChatModelNotConfiguredError, install_error_handlers
from rag_system.api.metrics import (
    CONTENT_TYPE,
    ServiceMetrics,
    TimedChatModel,
    TimedRetriever,
)
from rag_system.api.middleware import BodyLimitMiddleware, RequestContextMiddleware
from rag_system.api.schemas import (
    AskRequest,
    AskResponse,
    CitationBody,
    ErrorResponse,
    HealthResponse,
    Passage,
    SearchRequest,
    SearchResponse,
)
from rag_system.config import ApiSettings, GenerationSettings
from rag_system.corpus_index import CorpusIndex
from rag_system.documents import resolve_filter
from rag_system.generation import ChatModel, ContextPassage, build_passages, generate_answer


def create_app(
    index: CorpusIndex,
    *,
    chat_model: ChatModel | None = None,
    generation: GenerationSettings | None = None,
    api: ApiSettings | None = None,
) -> FastAPI:
    """Build the app over an index that already exists; the caller owns and closes the clients.

    Without ``chat_model`` the service is search-only and ``/ask`` answers 503. Endpoints are
    plain functions, which FastAPI runs in worker threads, because retrieval and the model
    clients are synchronous.
    """
    settings = generation or GenerationSettings()
    app = FastAPI(title="rag-system", description="Search and cited answers over one corpus.")
    limits = api or ApiSettings()
    metrics = ServiceMetrics()
    retriever = TimedRetriever(index.retriever, metrics)
    timed_model = TimedChatModel(chat_model, metrics) if chat_model is not None else None
    # The last one added runs first, so a refused body still gets a request id and a log line.
    app.add_middleware(BodyLimitMiddleware, max_bytes=limits.max_body_bytes)
    app.add_middleware(RequestContextMiddleware, metrics=metrics)
    install_error_handlers(app)

    @app.get("/health")
    def health() -> HealthResponse:
        return HealthResponse(
            documents=len(index.documents),
            chunks=index.chunk_count,
            skipped_files=len(index.failures),
            retriever=index.retriever.name,
            chat_model=chat_model.model_name if chat_model is not None else None,
        )

    @app.post("/search", responses=_error_responses(413, 422, 502, 503))
    def search(body: SearchRequest, request: Request) -> SearchResponse:
        where = resolve_filter(body.filters, index.documents, source_root=index.root)
        hits = retriever.retrieve(body.query, body.top_k, where)
        request.state.log_fields.update(top_k=body.top_k, hits=len(hits))
        passages = build_passages(hits, index.documents, source_root=index.root)
        return SearchResponse(
            retriever=index.retriever.name, hits=[_passage(passage) for passage in passages]
        )

    @app.post("/ask", responses=_error_responses(413, 422, 502, 503))
    def ask(body: AskRequest, request: Request) -> AskResponse:
        if timed_model is None:
            raise ChatModelNotConfiguredError
        top_k = body.top_k or settings.top_k
        request.state.log_fields.update(top_k=top_k, model=timed_model.model_name)
        answer = generate_answer(
            body.question,
            retriever,
            timed_model,
            index.documents,
            settings.model_copy(update={"top_k": top_k}),
            where=body.filters,
            source_root=index.root,
        )
        metrics.count_answer(answer)
        request.state.log_fields.update(
            passages=len(answer.context),
            dropped_passages=len(answer.dropped),
            citations=len(answer.citations),
            invalid_markers=len(answer.invalid_markers),
            declined=answer.declined,
            uncited=answer.uncited,
        )
        return AskResponse(
            answer=answer.text,
            model=answer.model,
            retriever=answer.retriever,
            model_called=answer.model_called,
            declined=answer.declined,
            uncited=answer.uncited,
            citations=[
                CitationBody(
                    number=citation.number,
                    chunk_id=citation.chunk_id,
                    document_id=citation.document_id,
                    source=citation.label,
                    start=citation.start,
                    end=citation.end,
                    pages=citation.pages,
                )
                for citation in answer.citations
            ],
            invalid_markers=answer.invalid_markers,
            passages=[_passage(passage) for passage in answer.context],
            dropped_passages=len(answer.dropped),
        )

    @app.get("/metrics", response_class=PlainTextResponse)
    def service_metrics() -> PlainTextResponse:
        """Request, stage and answer counts since the start, in the Prometheus text format."""
        return PlainTextResponse(metrics.render(), media_type=CONTENT_TYPE)

    return app


def _error_responses(*statuses: int) -> dict[int | str, dict[str, Any]]:
    """OpenAPI entries saying that these statuses carry an :class:`ErrorResponse`."""
    return {status: {"model": ErrorResponse} for status in statuses}


def _passage(passage: ContextPassage) -> Passage:
    chunk = passage.chunk
    return Passage(
        rank=passage.rank,
        score=passage.score,
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        source=passage.label,
        title=passage.title,
        start=chunk.start,
        end=chunk.end,
        pages=passage.pages,
        text=chunk.text,
        metadata=chunk.metadata,
    )
