"""Model adapters: EmbeddingGemma 2, Gemma 4 and Julia-1, behind the LiteLLM proxy."""

from functools import cache

from app.adapters.llm.litellm_embeddings_service import LiteLLMEmbeddingsClient
from app.ports.rag import EmbeddingsServicePort


@cache
def get_embeddings_client() -> EmbeddingsServicePort:
    """The embeddings client, and its connections, shared by the whole process."""
    return LiteLLMEmbeddingsClient()
