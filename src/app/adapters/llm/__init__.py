"""Model adapters: the embedding provider and the agent's language model."""

from app.config.settings import settings
from app.ports.rag import EmbeddingsServicePort


def get_embeddings_client() -> EmbeddingsServicePort:
    """The embedding provider selected by RAG_EMBEDDING_PROVIDER."""
    if settings.rag.EMBEDDING_PROVIDER in ("local", "litellm"):
        from app.adapters.llm.local_embeddings_service import LocalEmbeddingsClient

        return LocalEmbeddingsClient()
    from app.adapters.llm.embeddings_service import EmbeddingsClient

    return EmbeddingsClient()
