class RerankingError(Exception):
    """Base class for failures of a model-backed reranker."""


class RerankProviderError(RerankingError):
    """The rerank server could not be reached or answered with an error status.

    ``status_code`` is the HTTP status, or ``None`` when the request never got a response
    (connection refused, DNS failure, timeout): the server is unreachable.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RerankResponseError(RerankingError):
    """The server answered successfully but the body does not score every candidate once."""
