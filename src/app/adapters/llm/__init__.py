"""Model adapters: EmbeddingGemma 2, Gemma 4 and Julia-1, behind the LiteLLM proxy."""

from functools import cache

from app.adapters.llm.litellm_embeddings_service import LiteLLMEmbeddingsClient
from app.config.settings import settings
from app.ports.rag import EmbeddingsServicePort


@cache
def get_embeddings_client() -> EmbeddingsServicePort:
    """The embeddings client, and its connections, shared by the whole process.

    It uses the address and the key of the proxy that also serves the agent's model.
    """
    return LiteLLMEmbeddingsClient(
        settings.LITELLM_API_BASE, settings.LITELLM_API_KEY, settings.rag
    )
