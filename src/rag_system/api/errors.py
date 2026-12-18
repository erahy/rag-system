"""The single place where exceptions become HTTP responses.

Provider errors can quote internal URLs and upstream response bodies, so their text goes to the
log and the client gets a fixed message.
"""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from rag_system.api.schemas import ErrorDetail, ErrorResponse
from rag_system.embeddings.errors import EmbeddingError, EmbeddingProviderError
from rag_system.generation import ChatProviderError, GenerationError
from rag_system.observability import request_id_var
from rag_system.reranking import RerankingError, RerankProviderError
from rag_system.storage import StorageUnavailableError

logger = logging.getLogger(__name__)


class ChatModelNotConfiguredError(Exception):
    """``/ask`` was called on a service that has no chat model."""


def error_response(
    status: int,
    error_type: str,
    message: str,
    *,
    fields: list[str] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    detail = ErrorDetail(
        type=error_type, message=message, request_id=request_id_var.get(), fields=fields or []
    )
    return JSONResponse(
        ErrorResponse(error=detail).model_dump(), status_code=status, headers=headers
    )


def _is_unreachable(exc: Exception) -> bool:
    provider_errors = (ChatProviderError, EmbeddingProviderError, RerankProviderError)
    return isinstance(exc, provider_errors) and exc.status_code is None


async def _not_configured(_: Request, exc: Exception) -> JSONResponse:
    return error_response(
        503, "chat_model_not_configured", "No chat model is configured on this server."
    )


async def _generation_failed(_: Request, exc: Exception) -> JSONResponse:
    logger.error("answer generation failed: %s", exc)
    if _is_unreachable(exc):
        return error_response(
            503, "chat_model_unavailable", "The chat model server could not be reached."
        )
    return error_response(502, "chat_model_error", "The chat model did not return a usable answer.")


async def _embedding_failed(_: Request, exc: Exception) -> JSONResponse:
    logger.error("query embedding failed: %s", exc)
    if _is_unreachable(exc):
        return error_response(
            503, "embedding_unavailable", "The embedding server could not be reached."
        )
    return error_response(502, "embedding_error", "The query could not be embedded.")


async def _reranking_failed(_: Request, exc: Exception) -> JSONResponse:
    logger.error("reranking failed: %s", exc)
    if _is_unreachable(exc):
        return error_response(
            503, "reranker_unavailable", "The reranking server could not be reached."
        )
    return error_response(502, "reranker_error", "The results could not be reranked.")


async def _store_unavailable(_: Request, exc: Exception) -> JSONResponse:
    logger.error("vector store unavailable: %s", exc)
    return error_response(
        503, "vector_store_unavailable", "The vector database could not be reached."
    )


async def _invalid_request(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    problems = [
        (".".join(str(part) for part in error["loc"][1:]) or "body", error["msg"])
        for error in exc.errors()
    ]
    return error_response(
        422,
        "invalid_request",
        "; ".join(f"{field}: {message}" for field, message in problems),
        fields=list(dict.fromkeys(field for field, _ in problems)),
    )


async def _http_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, HTTPException)
    headers = dict(exc.headers) if exc.headers else None
    return error_response(exc.status_code, "http_error", str(exc.detail), headers=headers)


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ChatModelNotConfiguredError, _not_configured)
    app.add_exception_handler(GenerationError, _generation_failed)
    app.add_exception_handler(EmbeddingError, _embedding_failed)
    app.add_exception_handler(RerankingError, _reranking_failed)
    app.add_exception_handler(StorageUnavailableError, _store_unavailable)
    app.add_exception_handler(RequestValidationError, _invalid_request)
    app.add_exception_handler(HTTPException, _http_error)
