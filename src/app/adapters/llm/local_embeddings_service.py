"""Asynchronous embeddings from an OpenAI-compatible server or a LiteLLM proxy."""

import asyncio
import math
from typing import Sequence

import httpx
from pydantic import SecretStr

from app.config.settings import settings
from app.ports.rag import EmbeddingsServicePort
from app.utils.error import ConfigurationError, EmbeddingError

# A cold local model can take a while to answer its first request.
REQUEST_TIMEOUT_SECONDS = 60.0


class LocalEmbeddingsClient(EmbeddingsServicePort):
    """Shared, lazily initialized HTTP client for a local embedding model."""

    _instance: "LocalEmbeddingsClient | None" = None
    _client: httpx.AsyncClient | None = None

    def __new__(cls) -> "LocalEmbeddingsClient":
        """Reuse connections without opening one until the first request."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @staticmethod
    def _endpoint() -> tuple[str, SecretStr | None]:
        """The embedding server, or the LiteLLM proxy shared with the agent."""
        if settings.rag.EMBEDDING_PROVIDER == "litellm":
            if not settings.LITELLM_API_BASE:
                raise ConfigurationError(
                    "RAG_EMBEDDING_PROVIDER=litellm needs LITELLM_API_BASE"
                )
            return settings.LITELLM_API_BASE, settings.LITELLM_API_KEY
        return settings.rag.EMBEDDING_API_BASE, settings.rag.EMBEDDING_API_KEY

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            base, key = self._endpoint()
            self._client = httpx.AsyncClient(
                base_url=base.rstrip("/"),
                timeout=REQUEST_TIMEOUT_SECONDS,
                headers=(
                    {"Authorization": f"Bearer {key.get_secret_value()}"} if key else {}
                ),
            )
        return self._client

    async def _embed(
        self, text: str, prefix: str, dimensions: int | None = None
    ) -> list[float]:
        dimensions = (
            settings.rag.EMBEDDING_DIMENSIONS if dimensions is None else dimensions
        )
        try:
            response = await self._get_client().post(
                "/embeddings",
                json={"model": settings.rag.EMBEDDING_MODEL, "input": prefix + text},
            )
            response.raise_for_status()
            data = response.json()["data"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            # The server's message can quote the input: keep it out of the error.
            raise EmbeddingError("The local embedding server request failed") from error
        if not isinstance(data, list) or len(data) != 1:
            raise EmbeddingError(
                "The local server must return exactly one embedding per text"
            )
        values = data[0].get("embedding") if isinstance(data[0], dict) else None
        if not isinstance(values, list) or len(values) < dimensions:
            raise EmbeddingError(
                "The local model returned fewer dimensions than requested; "
                "set RAG_EMBEDDING_DIMENSIONS to the model's output size or less",
                details={
                    "requested": dimensions,
                    "returned": len(values) if isinstance(values, list) else None,
                },
            )
        # MRL: the first dimensions carry the meaning, so a prefix is a valid
        # vector once normalized again. Only true of models trained that way.
        values = values[:dimensions]
        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in values
        ):
            raise EmbeddingError("The local model returned a non-finite embedding")
        norm = math.hypot(*values)
        if norm == 0 or not math.isfinite(norm):
            raise EmbeddingError("The local model returned an invalid embedding norm")
        return [value / norm for value in values]

    async def embed_documents(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Embed one text per request in bounded batches, preserving input order."""
        batch_size = (
            settings.rag.EMBEDDING_BATCH_SIZE if batch_size is None else batch_size
        )
        if batch_size < 1:
            raise ConfigurationError("Embedding batch size must be positive")
        embeddings = []
        for start in range(0, len(texts), batch_size):
            # gather preserves order even when requests complete out of order.
            batch = await asyncio.gather(
                *(
                    self._embed(text, settings.rag.EMBEDDING_DOCUMENT_PREFIX)
                    for text in texts[start : start + batch_size]
                )
            )
            embeddings.extend(batch)
        return embeddings

    async def embed_query(
        self, text: str, dimensions: int | None = None
    ) -> list[float]:
        """Embed the question with the query prefix."""
        return await self._embed(text, settings.rag.EMBEDDING_QUERY_PREFIX, dimensions)

    async def close(self) -> None:
        """Close the HTTP transport without constructing a client."""
        client = self._client
        self._client = None
        if client is not None:
            await client.aclose()
