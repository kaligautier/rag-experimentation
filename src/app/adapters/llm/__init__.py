"""Model adapters: the embedding provider and the agent's language model."""

from app.adapters.llm.embeddings_service import EmbeddingsClient
from app.adapters.llm.litellm_embeddings_service import LiteLLMEmbeddingsClient
from app.config.settings import settings
from app.ports.rag import EmbeddingsServicePort


def get_embeddings_client() -> EmbeddingsServicePort:
    """The embedding provider selected by RAG_EMBEDDING_PROVIDER."""
    if settings.rag.EMBEDDING_PROVIDER == "litellm":
        return LiteLLMEmbeddingsClient()
    return EmbeddingsClient()
