"""Asynchronous embeddings from the LiteLLM proxy that also serves the agent.

A failure is reported with the status a gateway owes its callers (RFC 9110,
section 15): 503 when the proxy is unreachable or overloaded, 504 when it does
not answer in time, 502 when its answer cannot be used, and 500 when it refuses
a request that this application built from its own settings.

Error messages name the setting to fix. Neither they nor the logs quote the
embedded texts, which the proxy's own messages can contain (AIP-193).
"""

import itertools
import logging
import math
import time
from http import HTTPStatus
from typing import Sequence

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from app.config.settings import settings
from app.ports.rag import EmbeddingsServicePort
from app.utils.error import (
    AppError,
    ConfigurationError,
    EmbeddingError,
    EmbeddingTimeoutError,
    EmbeddingUnavailableError,
)

logger = logging.getLogger(__name__)

EMBEDDINGS_PATH = "/embeddings"
# A model the proxy has just loaded can take a while to answer its first request.
REQUEST_TIMEOUT_SECONDS = 60.0

KEY_REJECTED_MESSAGE = "LiteLLM rejected the application's key; check LITELLM_API_KEY"
REQUEST_REFUSED_MESSAGE = (
    "LiteLLM refused the embedding request; check LITELLM_API_BASE and "
    "RAG_EMBEDDING_MODEL"
)
UPSTREAM_FAILED_MESSAGE = "LiteLLM failed to embed the texts"
COUNT_MISMATCH_MESSAGE = "LiteLLM must return exactly one embedding per text"
INVALID_NORM_MESSAGE = "LiteLLM returned an embedding without a valid norm"
TOO_FEW_DIMENSIONS_MESSAGE = (
    "The embedding model returns fewer dimensions than RAG_EMBEDDING_DIMENSIONS; "
    "lower the setting to the model's output size"
)


class _Embedding(BaseModel):
    index: int
    embedding: list[float]


class _EmbeddingsResponse(BaseModel):
    """The fields this client reads from an OpenAI-compatible response."""

    # A malformed response can quote the embedded texts: keep it out of the logs.
    model_config = ConfigDict(hide_input_in_errors=True)

    data: list[_Embedding]


def _request_failure(error: httpx.HTTPError) -> AppError:
    """Classify a failed request by what its caller can do about it."""
    match error:
        case httpx.TimeoutException():
            return EmbeddingTimeoutError()
        case httpx.HTTPStatusError():
            return _status_failure(error.response.status_code)
        case httpx.TransportError():
            return EmbeddingUnavailableError()
        case _:
            return EmbeddingError()


def _status_failure(status: int) -> AppError:
    """Translate the proxy's error status into the error of this application."""
    details = {"upstream_status": status}
    match status:
        case HTTPStatus.REQUEST_TIMEOUT | HTTPStatus.GATEWAY_TIMEOUT:
            return EmbeddingTimeoutError(details=details)
        case HTTPStatus.TOO_MANY_REQUESTS | HTTPStatus.SERVICE_UNAVAILABLE:
            return EmbeddingUnavailableError(details=details)
        case HTTPStatus.UNAUTHORIZED | HTTPStatus.FORBIDDEN:
            return ConfigurationError(KEY_REJECTED_MESSAGE, details=details)
    if status < HTTPStatus.INTERNAL_SERVER_ERROR:
        # The request was built from the settings, so they are what to fix.
        return ConfigurationError(REQUEST_REFUSED_MESSAGE, details=details)
    return EmbeddingError(UPSTREAM_FAILED_MESSAGE, details=details)


def _unit_vector(values: list[float], dimensions: int) -> list[float]:
    """Keep the first dimensions and scale them to unit length.

    Models trained with Matryoshka Representation Learning put the meaning in
    the first dimensions, so the start of their vector is itself an embedding.
    """
    if len(values) < dimensions:
        raise ConfigurationError(
            TOO_FEW_DIMENSIONS_MESSAGE,
            details={"requested": dimensions, "returned": len(values)},
        )
    values = values[:dimensions]
    norm = math.hypot(*values)
    # A NaN or an infinite value makes the norm non-finite as well.
    if norm == 0 or not math.isfinite(norm):
        raise EmbeddingError(INVALID_NORM_MESSAGE)
    return [value / norm for value in values]


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000


class LiteLLMEmbeddingsClient(EmbeddingsServicePort):
    """Shared, lazily initialized HTTP client for the proxy's embeddings endpoint."""

    _instance: "LiteLLMEmbeddingsClient | None" = None
    _client: httpx.AsyncClient | None = None

    def __new__(cls) -> "LiteLLMEmbeddingsClient":
        """Reuse connections without opening one until the first request."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def _get_client(self) -> httpx.AsyncClient:
        """Use the proxy address and key configured for the agent's model."""
        if self._client is None:
            key = settings.LITELLM_API_KEY
            self._client = httpx.AsyncClient(
                base_url=settings.LITELLM_API_BASE,
                timeout=REQUEST_TIMEOUT_SECONDS,
                headers=(
                    {"Authorization": f"Bearer {key.get_secret_value()}"} if key else {}
                ),
            )
        return self._client

    async def _request(
        self, model: str, inputs: list[str], dimensions: int
    ) -> list[list[float]]:
        """Post the inputs and return one unit vector per input, in their order."""
        try:
            response = await self._get_client().post(
                EMBEDDINGS_PATH, json={"model": model, "input": inputs}
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise _request_failure(error) from error
        try:
            embeddings = _EmbeddingsResponse.model_validate_json(response.content).data
        except ValidationError as error:
            raise EmbeddingError() from error
        if len(embeddings) != len(inputs):
            raise EmbeddingError(COUNT_MISMATCH_MESSAGE)
        # The index of each embedding is the position of its input in the request.
        embeddings.sort(key=lambda embedding: embedding.index)
        return [
            _unit_vector(embedding.embedding, dimensions) for embedding in embeddings
        ]

    async def _embed(
        self, texts: Sequence[str], prefix: str, dimensions: int
    ) -> list[list[float]]:
        """Embed the texts in one request and log its outcome and duration."""
        model = settings.rag.EMBEDDING_MODEL
        started = time.perf_counter()
        try:
            vectors = await self._request(
                model, [prefix + text for text in texts], dimensions
            )
        except AppError as error:
            logger.warning(
                "LiteLLM embedding failed: model=%s texts=%d elapsed_ms=%.0f "
                "error_code=%s details=%s",
                model,
                len(texts),
                _elapsed_ms(started),
                error.error_code.name,
                error.details,
            )
            raise
        logger.debug(
            "LiteLLM embedded %d texts with %s in %.0f ms",
            len(texts),
            model,
            _elapsed_ms(started),
        )
        return vectors

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed chunks with the document prefix, in the order given.

        Args:
            texts: The chunks, sent RAG_EMBEDDING_BATCH_SIZE per request.

        Returns:
            One unit vector of RAG_EMBEDDING_DIMENSIONS values per chunk.

        Raises:
            EmbeddingUnavailableError: The proxy is unreachable or overloaded.
            EmbeddingTimeoutError: The proxy did not answer in time.
            EmbeddingError: The proxy failed or its answer cannot be used.
            ConfigurationError: The proxy refused the configured key, address,
                model or dimensions.
        """
        embeddings: list[list[float]] = []
        for batch in itertools.batched(texts, settings.rag.EMBEDDING_BATCH_SIZE):
            embeddings += await self._embed(
                batch,
                settings.rag.EMBEDDING_DOCUMENT_PREFIX,
                settings.rag.EMBEDDING_DIMENSIONS,
            )
        return embeddings

    async def embed_query(
        self, text: str, dimensions: int | None = None
    ) -> list[float]:
        """Embed a question with the query prefix.

        Args:
            text: The question.
            dimensions: Size of the vector when the search uses fewer dimensions
                than RAG_EMBEDDING_DIMENSIONS.

        Returns:
            One unit vector.

        Raises:
            AppError: The same errors as embed_documents.
        """
        [embedding] = await self._embed(
            [text],
            settings.rag.EMBEDDING_QUERY_PREFIX,
            settings.rag.EMBEDDING_DIMENSIONS if dimensions is None else dimensions,
        )
        return embedding

    async def close(self) -> None:
        """Close the HTTP transport without constructing a client."""
        client = self._client
        self._client = None
        if client is not None:
            await client.aclose()
