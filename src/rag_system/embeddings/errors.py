class EmbeddingError(Exception):
    """Base class for embedding failures."""


class EmbeddingInputError(EmbeddingError):
    """The texts passed to an embedder are not valid input (for example empty strings)."""


class EmbeddingProviderError(EmbeddingError):
    """The provider could not be reached or answered with an error status.

    ``status_code`` is the HTTP status, or ``None`` when the request never got a response
    (connection failure, timeout).
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class EmbeddingResponseError(EmbeddingError):
    """The provider answered successfully but the body is not a valid embeddings response."""
