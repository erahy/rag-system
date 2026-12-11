class GenerationError(Exception):
    """Base class for answer-generation failures."""


class ChatProviderError(GenerationError):
    """The chat model server could not be reached or answered with an error status.

    ``status_code`` is the HTTP status, or ``None`` when the request never got a response
    (connection refused, DNS failure, timeout): the server is unreachable.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ChatResponseError(GenerationError):
    """The server answered successfully but the body is not a usable chat completion."""


class ScriptExhaustedError(GenerationError):
    """A :class:`~rag_system.generation.scripted.ScriptedChatModel` has no responses left."""
