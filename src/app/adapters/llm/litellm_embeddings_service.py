"""Asynchronous embeddings from the LiteLLM proxy that also serves the agent.

A failure is reported with the status a gateway owes its callers (RFC 9110,
section 15): 503 when the proxy is unreachable or overloaded, 504 when it does
not answer in time, 502 when its answer cannot be used, and 500 when it refuses
a request that this application built from its own settings.

Error messages name the setting to fix. Neither they nor the logs quote the
embedded texts, which the proxy's own messages can contain (AIP-193).
"""

import asyncio
import base64
import itertools
import logging
import math
import time
from collections.abc import Sequence
from http import HTTPStatus
from urllib.request import proxy_bypass

import httpx
from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError

from app.config.settings import RagSettings
from app.ports.rag import EmbeddingsServicePort
from app.utils.error import (
    AppError,
    ConfigurationError,
    EmbeddingError,
    EmbeddingTimeoutError,
    EmbeddingUnavailableError,
)
from app.utils.tracing import model_call_span

logger = logging.getLogger(__name__)

EMBEDDINGS_PATH = "/embeddings"
# A model the proxy has just loaded can take a while to answer its first request.
REQUEST_TIMEOUT_SECONDS = 60.0
# Without a Retry-After header, the waits add up to 62 seconds: enough to outlast
# a limit counted per minute.
MAX_ATTEMPTS = 6
MAX_RETRY_DELAY_SECONDS = 60.0

ACCESS_REFUSED_MESSAGE = (
    "LiteLLM refused access; check LITELLM_API_KEY and that it may use "
    "RAG_EMBEDDING_MODEL"
)
REQUEST_REFUSED_MESSAGE = (
    "LiteLLM refused the embedding request; check LITELLM_API_BASE, "
    "RAG_EMBEDDING_MODEL, RAG_EMBEDDING_BATCH_SIZE and that the text fits the model "
    "(RAG_CHUNK_SIZE for documents)"
)
INVALID_REQUEST_MESSAGE = (
    "The request to LiteLLM is not valid HTTP; check LITELLM_API_KEY and "
    "LITELLM_API_BASE"
)
# llama.cpp answers 500 to a text above its physical batch size.
UPSTREAM_FAILED_MESSAGE = (
    "LiteLLM failed to embed the texts; if its log says that a text is too long, lower "
    "RAG_CHUNK_SIZE or raise the limit where the model is served"
)
COUNT_MISMATCH_MESSAGE = (
    "LiteLLM must return exactly one embedding per text; set "
    "RAG_EMBEDDING_BATCH_SIZE=1 if the model takes one text per request"
)
TRUNCATION_MESSAGE = (
    "The embedding server cuts texts of RAG_CHUNK_SIZE tokens without an error; lower "
    "the setting, or turn truncation off where the model is served"
)
# On a GPU, two computations of one text differ by about 1e-4 per value; two texts
# that differ only at the end, by more than 1e-2 (EmbeddingGemma 2, 1,900 tokens).
SAME_TEXT_TOLERANCE = 1e-3
MEDIA_REFUSED_MESSAGE = (
    "The embedding server did not read the file; check that it is started with the "
    "model's image and audio part (llama.cpp: --mmproj) and, for a long voice note, "
    "its batch size (--ubatch-size)"
)
INVALID_NORM_MESSAGE = "LiteLLM returned an embedding without a valid norm"
DIMENSIONS_MISMATCH_MESSAGE = (
    "RAG_EMBEDDING_MODEL does not return the 768 values of EmbeddingGemma 2; check "
    "which model the proxy serves under that name"
)


# The names that OpenAI's audio input gives to the formats.
AUDIO_FORMATS = {"audio/wav": "wav", "audio/mpeg": "mp3"}

# A text, or the content parts that llama.cpp reads an image or a sound from.
EmbeddingInput = str | dict[str, list[dict]]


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
            return EmbeddingTimeoutError(
                details={"timeout_seconds": REQUEST_TIMEOUT_SECONDS}
            )
        case httpx.HTTPStatusError():
            return _status_failure(error.response.status_code)
        case httpx.TransportError():
            return EmbeddingUnavailableError(details={"reason": type(error).__name__})
        case _:
            return EmbeddingError(details={"reason": type(error).__name__})


def _status_failure(status: int) -> AppError:
    """Translate the proxy's error status into the error of this application."""
    details = {"upstream_status": status}
    match status:
        case HTTPStatus.REQUEST_TIMEOUT | HTTPStatus.GATEWAY_TIMEOUT:
            return EmbeddingTimeoutError(details=details)
        case HTTPStatus.TOO_MANY_REQUESTS | HTTPStatus.SERVICE_UNAVAILABLE:
            return EmbeddingUnavailableError(details=details)
        case HTTPStatus.UNAUTHORIZED | HTTPStatus.FORBIDDEN:
            return ConfigurationError(ACCESS_REFUSED_MESSAGE, details=details)
    if status < HTTPStatus.INTERNAL_SERVER_ERROR:
        # An unknown model and a text that is too long are both a 400: name both.
        return ConfigurationError(REQUEST_REFUSED_MESSAGE, details=details)
    return EmbeddingError(UPSTREAM_FAILED_MESSAGE, details=details)


def _retry_delay(error: EmbeddingUnavailableError, attempt: int) -> float | None:
    """Seconds before the next attempt, or None when the failure must be reported.

    Only a proxy that answers 429 or 503 is worth waiting for: one that cannot be
    reached is reported at once.
    """
    if attempt >= MAX_ATTEMPTS or not isinstance(
        error.__cause__, httpx.HTTPStatusError
    ):
        return None
    try:
        delay = float(error.__cause__.response.headers.get("retry-after", ""))
    except ValueError:  # Absent, or an HTTP date.
        delay = 2.0**attempt
    return delay if 0 <= delay <= MAX_RETRY_DELAY_SECONDS else None


def _direct_mounts(address: str) -> dict[str, None] | None:
    """Reach the address directly when the system's proxy exceptions list it.

    httpx reads the system proxy but not the exceptions of macOS, which LiteLLM
    honours for the agent. The key would go to the wrong server.
    """
    return {address: None} if proxy_bypass(httpx.URL(address).host) else None


def _media_input(content: bytes, mime_type: str) -> EmbeddingInput:
    """Describe a file as OpenAI's chat API does; embeddings have no standard form."""
    data = base64.b64encode(content).decode("ascii")
    if mime_type in AUDIO_FORMATS:
        audio = {"data": data, "format": AUDIO_FORMATS[mime_type]}
        return {"content": [{"type": "input_audio", "input_audio": audio}]}
    image = {"url": f"data:{mime_type};base64,{data}"}
    return {"content": [{"type": "image_url", "image_url": image}]}


def _truncation_probe(size: int) -> list[str]:
    """Two texts of about `size` tokens that differ only in their last twentieth."""
    tail = max(size // 20, 1)
    head = ["trail"] * (size - tail)
    return [" ".join(head + [word] * tail) for word in ("mountain", "invoice")]


def _unit_vector(values: list[float], dimensions: int) -> list[float]:
    """Keep the first dimensions and scale them to unit length.

    Models trained with Matryoshka Representation Learning put the meaning in
    the first dimensions, so the start of their vector is itself an embedding.
    """
    values = values[:dimensions]
    norm = math.hypot(*values)
    # A NaN or an infinite value makes the norm non-finite as well.
    if norm == 0 or not math.isfinite(norm):
        raise EmbeddingError(INVALID_NORM_MESSAGE, details={"dimensions": dimensions})
    return [value / norm for value in values]


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000


class LiteLLMEmbeddingsClient(EmbeddingsServicePort):
    """HTTP client for the proxy's embeddings endpoint, opened by the first request."""

    def __init__(
        self, api_base: str, api_key: SecretStr | None, config: RagSettings
    ) -> None:
        self._api_base = api_base
        self._api_key = api_key
        self._config = config
        self._client: httpx.AsyncClient | None = None
        self._truncation_checked = False

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            key = self._api_key
            self._client = httpx.AsyncClient(
                base_url=self._api_base,
                timeout=REQUEST_TIMEOUT_SECONDS,
                mounts=_direct_mounts(self._api_base),
                headers=(
                    {"Authorization": f"Bearer {key.get_secret_value()}"} if key else {}
                ),
            )
        return self._client

    async def _request(
        self, model: str, inputs: list[EmbeddingInput], dimensions: int
    ) -> list[list[float]]:
        """Post the inputs and return one unit vector per input, in their order."""
        try:
            response = await self._get_client().post(
                EMBEDDINGS_PATH, json={"model": model, "input": inputs}
            )
            response.raise_for_status()
        except httpx.LocalProtocolError:
            # Its message quotes the refused header: keep the key out of the logs.
            raise ConfigurationError(INVALID_REQUEST_MESSAGE) from None
        except httpx.HTTPError as error:
            raise _request_failure(error) from error
        try:
            embeddings = _EmbeddingsResponse.model_validate_json(response.content).data
        except ValidationError as error:
            raise EmbeddingError(
                details={"validation_errors": error.error_count()}
            ) from error
        # The index of each embedding is the position of its input in the request. A
        # repeated index would give a text the vector of another one.
        embeddings.sort(key=lambda embedding: embedding.index)
        if [embedding.index for embedding in embeddings] != list(range(len(inputs))):
            raise EmbeddingError(
                COUNT_MISMATCH_MESSAGE,
                details={"requested": len(inputs), "returned": len(embeddings)},
            )
        # Only a search may use the start of a vector: a stored one is never cut.
        expected = self._config.EMBEDDING_DIMENSIONS
        for embedding in embeddings:
            if len(embedding.embedding) != expected:
                raise ConfigurationError(
                    DIMENSIONS_MISMATCH_MESSAGE,
                    details={
                        "requested": expected,
                        "returned": len(embedding.embedding),
                    },
                )
        return [
            _unit_vector(embedding.embedding, dimensions) for embedding in embeddings
        ]

    async def _embed(
        self, inputs: Sequence[EmbeddingInput], dimensions: int
    ) -> list[list[float]]:
        """Embed the inputs in one request, trace it and log its outcome."""
        model = self._config.EMBEDDING_MODEL
        started = time.perf_counter()
        try:
            with model_call_span("embeddings", model) as span:
                span.set_attribute("gen_ai.embeddings.dimension.count", dimensions)
                span.set_attribute("embeddings.input_count", len(inputs))
                vectors = await self._request(model, list(inputs), dimensions)
        except AppError as error:
            logger.warning(
                "LiteLLM embedding failed: model=%s inputs=%d elapsed_ms=%.0f "
                "error_code=%s details=%s",
                model,
                len(inputs),
                _elapsed_ms(started),
                error.error_code.name,
                error.details,
            )
            raise
        logger.debug(
            "LiteLLM embedded %d inputs with %s in %.0f ms",
            len(inputs),
            model,
            _elapsed_ms(started),
        )
        return vectors

    async def _embed_batch(self, batch: Sequence[EmbeddingInput]) -> list[list[float]]:
        """Embed one batch, waiting for a proxy that limits or refuses the load.

        Nothing is stored before the last batch, so giving up on the first 429
        would lose the whole document.
        """
        attempt = 0
        while True:
            attempt += 1
            try:
                return await self._embed(batch, self._config.EMBEDDING_DIMENSIONS)
            except EmbeddingUnavailableError as error:
                delay = _retry_delay(error, attempt)
                if delay is None:
                    raise
            logger.info("LiteLLM is overloaded; next attempt in %.0f s", delay)
            await asyncio.sleep(delay)

    async def _require_whole_texts(self) -> None:
        """Refuse to index on a server that silently drops the end of a chunk.

        Some servers cut a long text and answer 200: the end of the chunk is then
        never found. Two long texts that differ only at the end get the same vector
        there. Checked once per process, before the first document.

        A server that refuses the long texts does not cut them: the document may
        still have only shorter chunks, and embedding them reports any real failure.
        """
        if self._truncation_checked:
            return
        size = self._config.CHUNK_SIZE
        prefix = self._config.EMBEDDING_DOCUMENT_PREFIX
        probe = [prefix + text for text in _truncation_probe(size)]
        vectors: list[list[float]] = []
        try:
            for batch in itertools.batched(probe, self._config.EMBEDDING_BATCH_SIZE):
                vectors += await self._embed_batch(batch)
        except (EmbeddingError, ConfigurationError) as error:
            logger.warning(
                "The embedding server refuses texts of RAG_CHUNK_SIZE=%d tokens: %s",
                size,
                error.details,
            )
            return
        if all(
            math.isclose(first, second, abs_tol=SAME_TEXT_TOLERANCE)
            for first, second in zip(*vectors, strict=True)
        ):
            raise ConfigurationError(TRUNCATION_MESSAGE, details={"chunk_size": size})
        self._truncation_checked = True

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed chunks with the document prefix, in the order given.

        Args:
            texts: The chunks, sent RAG_EMBEDDING_BATCH_SIZE per request.

        Returns:
            One unit vector of EMBEDDING_DIMENSIONS values per chunk.

        Raises:
            EmbeddingUnavailableError: The proxy is unreachable, or still overloaded
                after the last attempt.
            EmbeddingTimeoutError: The proxy did not answer in time.
            EmbeddingError: The proxy failed or its answer cannot be used.
            ConfigurationError: The proxy refused the configured key, address,
                model or dimensions, or cuts texts of RAG_CHUNK_SIZE tokens.
        """
        embeddings: list[list[float]] = []
        if texts:
            await self._require_whole_texts()
        prefix = self._config.EMBEDDING_DOCUMENT_PREFIX
        inputs = [prefix + text for text in texts]
        for batch in itertools.batched(inputs, self._config.EMBEDDING_BATCH_SIZE):
            embeddings += await self._embed_batch(batch)
        return embeddings

    async def embed_media(self, content: bytes, mime_type: str) -> list[float]:
        """Embed one image or voice note, without a prefix: the model has none for them.

        Args:
            content: The file.
            mime_type: Its MIME type, one of those of `app.services.rag.media`.

        Returns:
            One unit vector of EMBEDDING_DIMENSIONS values, comparable to a text's.

        Raises:
            AppError: The same errors as embed_documents. A server without the image
                and audio part of the model is the most likely one.
        """
        try:
            [embedding] = await self._embed_batch([_media_input(content, mime_type)])
        except (EmbeddingError, ConfigurationError) as error:
            if error.details.get("upstream_status") in (
                None,
                HTTPStatus.UNAUTHORIZED,
                HTTPStatus.FORBIDDEN,
            ):
                raise
            raise type(error)(MEDIA_REFUSED_MESSAGE, details=error.details) from error
        return embedding

    async def embed_query(
        self, text: str, dimensions: int | None = None
    ) -> list[float]:
        """Embed a question with the query prefix.

        Args:
            text: The question.
            dimensions: Size of the vector when the search uses fewer dimensions
                than the stored vectors.

        Returns:
            One unit vector.

        Raises:
            AppError: The same errors as embed_documents.
        """
        [embedding] = await self._embed(
            [self._config.EMBEDDING_QUERY_PREFIX + text],
            self._config.EMBEDDING_DIMENSIONS if dimensions is None else dimensions,
        )
        return embedding

    async def close(self) -> None:
        """Close the HTTP transport without constructing a client."""
        client = self._client
        self._client = None
        if client is not None:
            await client.aclose()
