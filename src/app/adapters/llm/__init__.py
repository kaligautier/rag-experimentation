"""Model adapters: EmbeddingGemma 2 and Gemma 4, both behind the LiteLLM proxy."""

from app.adapters.llm.litellm_embeddings_service import LiteLLMEmbeddingsClient
from app.ports.rag import EmbeddingsServicePort


def get_embeddings_client() -> EmbeddingsServicePort:
    """The embeddings client shared by the API and the agent's tools."""
    return LiteLLMEmbeddingsClient()
