from rag_system.config import ChatProvider, GenerationSettings
from rag_system.generation.base import ChatModel
from rag_system.generation.openai_compatible import OpenAICompatibleChatModel


def build_judge_model(settings: GenerationSettings) -> ChatModel:
    """Create the model that grades answers: ``judge_model``, or the chat model, at temperature 0.

    Raises:
        ValueError: neither ``settings.judge_model`` nor ``settings.model`` is set.
    """
    model = settings.judge_model or settings.model
    return build_chat_model(settings.model_copy(update={"model": model, "temperature": 0.0}))


def build_chat_model(settings: GenerationSettings) -> ChatModel:
    """Create the configured chat model. HTTP models hold a connection pool: close them.

    Raises:
        ValueError: ``settings.model`` is not set.
    """
    match settings.provider:
        case ChatProvider.OPENAI_COMPATIBLE:
            if settings.model is None:
                raise ValueError(
                    "a chat model name is required: set RAG_GENERATION__MODEL "
                    "(for example llama3.1:8b on a local Ollama server)"
                )
            return OpenAICompatibleChatModel(
                model=settings.model,
                base_url=settings.base_url,
                api_key=settings.api_key,
                temperature=settings.temperature,
                timeout=settings.timeout,
                max_retries=settings.max_retries,
            )
