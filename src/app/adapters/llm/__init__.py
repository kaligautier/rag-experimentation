"""Model adapters: EmbeddingGemma 2 and Gemma 4, both behind the LiteLLM proxy."""

from functools import cache

from app.adapters.llm.litellm_embeddings_service import LiteLLMEmbeddingsClient
from app.ports.rag import EmbeddingsServicePort


@cache
def get_embeddings_client() -> EmbeddingsServicePort:
    """The embeddings client, and its connections, shared by the whole process."""
    return LiteLLMEmbeddingsClient()
