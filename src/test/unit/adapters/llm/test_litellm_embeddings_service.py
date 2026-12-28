"""LiteLLM embeddings keep prefixes and order, and classify every failure."""

import json
import logging
import math
import traceback
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

from app.adapters.llm import litellm_embeddings_service
from app.adapters.llm.litellm_embeddings_service import LiteLLMEmbeddingsClient
from app.utils.error import (
    ConfigurationError,
    EmbeddingError,
    EmbeddingTimeoutError,
    EmbeddingUnavailableError,
)

MODEL_DIMENSIONS = 8
# Normalizes to 0.6 and 0.8 followed by zeros.
DEFAULT_VECTOR = [3.0, 4.0] + [0.0] * (MODEL_DIMENSIONS - 2)
SECRET_TEXT = "confidential question"


def axis(position: int, length: float = 1.0) -> list[float]:
    """A vector along one axis: its position tells the texts apart."""
    return [length if index == position else 0.0 for index in range(MODEL_DIMENSIONS)]


def fake_settings(**overrides) -> SimpleNamespace:
    values = {"LITELLM_API_BASE": "http://proxy.test/v1", "LITELLM_API_KEY": None}
    return SimpleNamespace(
        **(values | overrides),
        rag=SimpleNamespace(
            EMBEDDING_MODEL="embeddinggemma-2",
            EMBEDDING_DIMENSIONS=MODEL_DIMENSIONS,
            EMBEDDING_BATCH_SIZE=2,
            CHUNK_SIZE=40,
            EMBEDDING_QUERY_PREFIX="query: ",
            EMBEDDING_DOCUMENT_PREFIX="document: ",
        ),
    )


class FakeProxy:
    """A LiteLLM proxy that records requests and answers from a table of vectors."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.connections = 0
        self.vectors: dict[str, list] = {}
        self.status = 200
        # Answered one by one before `status`.
        self.statuses: list[int] = []
        self.headers: dict[str, str] = {}
        self.options: dict = {}
        self.waits: list[float] = []
        self.failure: httpx.HTTPError | None = None
        self.content: bytes | None = None
        self.arrange = lambda data: data

    @property
    def bodies(self) -> list[dict]:
        return [json.loads(request.content) for request in self.requests]

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.failure is not None:
            raise self.failure
        inputs = json.loads(request.content)["input"]
        status = self.statuses.pop(0) if self.statuses else self.status
        if status != 200:
            # A real proxy can quote the input in its error message.
            return httpx.Response(
                status, headers=self.headers, json={"error": {"message": inputs}}
            )
        if self.content is not None:
            return httpx.Response(200, content=self.content)
        data = [
            {
                "object": "embedding",
                "index": index,
                "embedding": (
                    self.vectors.get(item, DEFAULT_VECTOR)
                    if isinstance(item, str)
                    else DEFAULT_VECTOR
                ),
            }
            for index, item in enumerate(inputs)
        ]
        # json.dumps writes NaN and Infinity, which a faulty server could send.
        return httpx.Response(200, content=json.dumps({"data": self.arrange(data)}))


@pytest.fixture
def proxy(monkeypatch):
    """A fake proxy and the settings pointing to it."""
    proxy = FakeProxy()
    real_client = httpx.AsyncClient

    def connect(**kwargs):
        proxy.connections += 1
        proxy.options = kwargs
        return real_client(transport=httpx.MockTransport(proxy.handle), **kwargs)

    async def sleep(seconds):
        proxy.waits.append(seconds)

    monkeypatch.setattr(litellm_embeddings_service.httpx, "AsyncClient", connect)
    monkeypatch.setattr(
        litellm_embeddings_service, "asyncio", SimpleNamespace(sleep=sleep)
    )
    monkeypatch.setattr(litellm_embeddings_service, "proxy_bypass", lambda host: False)
    monkeypatch.setattr(
        litellm_embeddings_service,
        "settings",
        fake_settings(LITELLM_API_KEY=SecretStr("proxy-key")),
    )
    return proxy


@pytest.fixture
def client(proxy):
    client = LiteLLMEmbeddingsClient()
    # Its own tests turn this check back on.
    client._truncation_checked = True
    return client


async def should_connect_on_first_use_and_reuse_the_connection(proxy, client):
    assert proxy.connections == 0

    await client.embed_query("First question")
    await client.embed_query("Second question")

    assert proxy.connections == 1
    assert {str(request.url) for request in proxy.requests} == {
        "http://proxy.test/v1/embeddings"
    }


async def should_authenticate_with_the_proxy_key(proxy, client):
    await client.embed_query("Question")

    assert proxy.requests[0].headers["authorization"] == "Bearer proxy-key"


async def should_send_no_credentials_to_a_proxy_without_a_key(
    proxy, client, monkeypatch
):
    monkeypatch.setattr(litellm_embeddings_service, "settings", fake_settings())

    await client.embed_query("Question")

    assert "authorization" not in proxy.requests[0].headers


@pytest.mark.parametrize(
    ("excepted_host", "mounts"),
    [("proxy.test", {"http://proxy.test/v1": None}), ("other.test", None)],
)
async def should_honour_the_exceptions_of_the_system_proxy(
    proxy, client, monkeypatch, excepted_host, mounts
):
    monkeypatch.setattr(
        litellm_embeddings_service, "proxy_bypass", lambda host: host == excepted_host
    )

    await client.embed_query("Question")

    assert proxy.options["mounts"] == mounts


async def should_send_the_prefixed_question_and_return_a_unit_vector(proxy, client):
    result = await client.embed_query("What is GR20?")

    assert proxy.bodies == [
        {"model": "embeddinggemma-2", "input": ["query: What is GR20?"]}
    ]
    assert result == pytest.approx([0.6, 0.8] + [0.0] * (MODEL_DIMENSIONS - 2))


async def should_send_documents_in_batches_and_keep_their_order(proxy, client):
    texts = ["first", "second", "third"]
    for position, text in enumerate(texts):
        proxy.vectors[f"document: {text}"] = axis(position, length=2.0)

    results = await client.embed_documents(texts)

    assert [body["input"] for body in proxy.bodies] == [
        ["document: first", "document: second"],
        ["document: third"],
    ]
    assert results == [pytest.approx(axis(position)) for position in range(3)]


async def should_order_vectors_by_index_whatever_the_response_order(proxy, client):
    proxy.vectors = {"document: first": axis(0), "document: second": axis(1)}
    proxy.arrange = lambda data: data[::-1]

    results = await client.embed_documents(["first", "second"])

    assert results == [pytest.approx(axis(0)), pytest.approx(axis(1))]


async def should_embed_no_documents_without_calling_the_proxy(proxy, client):
    assert await client.embed_documents([]) == []
    assert proxy.connections == 0


@pytest.mark.parametrize(
    ("mime_type", "part"),
    [
        (
            "image/png",
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,ZmlsZQ=="},
            },
        ),
        (
            "audio/wav",
            {
                "type": "input_audio",
                "input_audio": {"data": "ZmlsZQ==", "format": "wav"},
            },
        ),
        (
            "audio/mpeg",
            {
                "type": "input_audio",
                "input_audio": {"data": "ZmlsZQ==", "format": "mp3"},
            },
        ),
    ],
)
async def should_send_an_image_or_a_sound_as_a_content_part_without_a_prefix(
    proxy, client, mime_type, part
):
    result = await client.embed_media(b"file", mime_type)

    assert proxy.bodies == [
        {"model": "embeddinggemma-2", "input": [{"content": [part]}]}
    ]
    assert result == pytest.approx([0.6, 0.8] + [0.0] * (MODEL_DIMENSIONS - 2))


@pytest.mark.parametrize(
    ("status", "error_class", "hint"),
    [
        # llama.cpp without --mmproj answers 500.
        (500, EmbeddingError, "--mmproj"),
        (400, ConfigurationError, "--mmproj"),
        (401, ConfigurationError, "LITELLM_API_KEY"),
    ],
)
async def should_name_the_missing_model_part_when_the_server_refuses_a_file(
    proxy, client, status, error_class, hint
):
    proxy.status = status

    with pytest.raises(error_class, match=hint) as caught:
        await client.embed_media(b"file", "image/png")

    assert caught.value.details == {"upstream_status": status}


async def should_keep_a_unit_prefix_when_fewer_dimensions_are_requested(proxy, client):
    proxy.vectors["query: short"] = [3.0, 4.0, 12.0] + [1.0] * (MODEL_DIMENSIONS - 3)

    result = await client.embed_query("short", dimensions=2)

    assert result == pytest.approx([0.6, 0.8])


@pytest.mark.parametrize("returned", [MODEL_DIMENSIONS - 1, MODEL_DIMENSIONS + 1])
async def should_blame_the_settings_when_the_model_has_another_size(
    proxy, client, returned
):
    proxy.vectors["document: text"] = [1.0] * returned

    with pytest.raises(ConfigurationError) as error:
        await client.embed_documents(["text"])

    assert error.value.message == litellm_embeddings_service.DIMENSIONS_MISMATCH_MESSAGE
    assert error.value.details == {
        "requested": MODEL_DIMENSIONS,
        "returned": returned,
    }


@pytest.mark.parametrize(
    "vector",
    [
        pytest.param([0.0] * MODEL_DIMENSIONS, id="zero"),
        pytest.param([math.nan] + [1.0] * (MODEL_DIMENSIONS - 1), id="nan"),
        pytest.param([math.inf] + [1.0] * (MODEL_DIMENSIONS - 1), id="infinite"),
        pytest.param(["one"] * MODEL_DIMENSIONS, id="not-numbers"),
    ],
)
async def should_reject_unusable_vectors(proxy, client, vector):
    proxy.vectors["query: bad"] = vector

    with pytest.raises(EmbeddingError) as error:
        await client.embed_query("bad")

    assert error.value.status_code == 502


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"<html>confidential question</html>", id="not-json"),
        pytest.param(b'{"data": [{"index": 0}]}', id="no-embedding"),
        pytest.param(b'{"error": "confidential question"}', id="no-data"),
    ],
)
async def should_reject_a_response_that_is_not_embeddings(proxy, client, content):
    proxy.content = content

    with pytest.raises(EmbeddingError) as error:
        await client.embed_query(SECRET_TEXT)

    assert error.value.status_code == 502
    assert SECRET_TEXT not in f"{error.value} {error.value.__cause__}"


async def should_reject_a_response_that_skips_a_text(proxy, client):
    proxy.arrange = lambda data: data[:1]

    with pytest.raises(EmbeddingError) as error:
        await client.embed_documents(["first", "second"])

    assert error.value.message == litellm_embeddings_service.COUNT_MISMATCH_MESSAGE
    assert error.value.details == {"requested": 2, "returned": 1}


async def should_reject_a_response_that_repeats_an_index(proxy, client):
    proxy.arrange = lambda data: [item | {"index": 0} for item in data]

    with pytest.raises(EmbeddingError) as error:
        await client.embed_documents(["first", "second"])

    assert error.value.message == litellm_embeddings_service.COUNT_MISMATCH_MESSAGE


async def should_wait_as_long_as_the_proxy_asks_and_keep_the_document(proxy, client):
    proxy.statuses = [200, 429]
    proxy.headers = {"Retry-After": "7"}

    results = await client.embed_documents(["first", "second", "third"])

    assert len(results) == 3
    assert proxy.waits == [7.0]
    assert [len(body["input"]) for body in proxy.bodies] == [2, 1, 1]


async def should_give_up_on_a_proxy_that_stays_overloaded(proxy, client):
    proxy.status = 503

    with pytest.raises(EmbeddingUnavailableError):
        await client.embed_documents(["first"])

    assert proxy.waits == [2.0, 4.0, 8.0, 16.0, 32.0]
    assert len(proxy.requests) == litellm_embeddings_service.MAX_ATTEMPTS


async def should_not_wait_longer_than_a_caller_would(proxy, client):
    proxy.status = 429
    proxy.headers = {"Retry-After": "3600"}

    with pytest.raises(EmbeddingUnavailableError):
        await client.embed_documents(["first"])

    assert proxy.waits == []


async def should_report_an_unreachable_proxy_without_waiting(proxy, client):
    proxy.failure = httpx.ConnectError("connection refused")

    with pytest.raises(EmbeddingUnavailableError):
        await client.embed_documents(["first"])

    assert proxy.waits == []


async def should_not_keep_a_question_waiting(proxy, client):
    proxy.status = 429

    with pytest.raises(EmbeddingUnavailableError):
        await client.embed_query("Question")

    assert proxy.waits == []


async def should_refuse_to_index_when_the_server_cuts_long_texts(proxy, client):
    """The fake proxy gives both texts of the check the same vector."""
    client._truncation_checked = False

    with pytest.raises(ConfigurationError) as error:
        await client.embed_documents(["first"])

    assert error.value.message == litellm_embeddings_service.TRUNCATION_MESSAGE
    assert error.value.details == {"chunk_size": 40}
    assert len(proxy.requests) == 1


async def should_see_a_cut_through_the_rounding_of_a_gpu(proxy, client):
    client._truncation_checked = False
    first, second = litellm_embeddings_service._truncation_probe(40)
    rounded = axis(0)
    rounded[1] = 1e-4
    proxy.vectors = {f"document: {first}": axis(0), f"document: {second}": rounded}

    with pytest.raises(ConfigurationError) as error:
        await client.embed_documents(["first"])

    assert error.value.message == litellm_embeddings_service.TRUNCATION_MESSAGE


@pytest.mark.parametrize("refusal", [400, 500])
async def should_index_shorter_chunks_when_the_server_refuses_long_texts(
    proxy, client, refusal
):
    """A refusal is not a silent cut, and the document may have no long chunk."""
    client._truncation_checked = False
    proxy.statuses = [refusal]

    vectors = await client.embed_documents(["first"])

    assert len(vectors) == 1
    assert [len(body["input"]) for body in proxy.bodies] == [2, 1]


async def should_check_once_that_long_texts_are_embedded_whole(proxy, client):
    client._truncation_checked = False
    probe = litellm_embeddings_service._truncation_probe(40)
    for position, text in enumerate(probe):
        assert len(text.split()) == 40
        proxy.vectors[f"document: {text}"] = axis(position)

    await client.embed_documents(["first"])
    await client.embed_documents(["second"])

    assert [len(body["input"]) for body in proxy.bodies] == [2, 1, 1]


async def should_keep_a_refused_header_out_of_the_traceback(proxy, client):
    proxy.failure = httpx.LocalProtocolError("Illegal header value b'Bearer test-key'")

    with pytest.raises(ConfigurationError) as error:
        await client.embed_query("Question")

    assert error.value.message == litellm_embeddings_service.INVALID_REQUEST_MESSAGE
    assert "test-key" not in "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize(
    ("upstream_status", "expected", "status"),
    [
        (400, ConfigurationError, 500),
        (401, ConfigurationError, 500),
        (403, ConfigurationError, 500),
        (404, ConfigurationError, 500),
        (408, EmbeddingTimeoutError, 504),
        (429, EmbeddingUnavailableError, 503),
        (500, EmbeddingError, 502),
        (502, EmbeddingError, 502),
        (503, EmbeddingUnavailableError, 503),
        (504, EmbeddingTimeoutError, 504),
    ],
)
async def should_translate_a_proxy_error_into_the_status_owed_to_the_caller(
    proxy, client, upstream_status, expected, status
):
    proxy.status = upstream_status

    with pytest.raises(expected) as error:
        await client.embed_query(SECRET_TEXT)

    assert error.value.status_code == status
    assert error.value.details == {"upstream_status": upstream_status}
    assert SECRET_TEXT not in f"{error.value} {error.value.__cause__}"


@pytest.mark.parametrize(
    ("upstream_status", "message"),
    [
        (401, litellm_embeddings_service.ACCESS_REFUSED_MESSAGE),
        (404, litellm_embeddings_service.REQUEST_REFUSED_MESSAGE),
        (500, litellm_embeddings_service.UPSTREAM_FAILED_MESSAGE),
    ],
)
async def should_name_what_to_fix_in_the_error_message(
    proxy, client, upstream_status, message
):
    proxy.status = upstream_status

    with pytest.raises(Exception) as error:
        await client.embed_query("Question")

    assert error.value.message == message


@pytest.mark.parametrize(
    ("failure", "expected", "status"),
    [
        (httpx.ConnectError("connection refused"), EmbeddingUnavailableError, 503),
        (httpx.ReadError("connection reset"), EmbeddingUnavailableError, 503),
        (httpx.ConnectTimeout("no answer"), EmbeddingTimeoutError, 504),
        (httpx.ReadTimeout("no answer"), EmbeddingTimeoutError, 504),
        (httpx.TooManyRedirects("redirect loop"), EmbeddingError, 502),
    ],
)
async def should_report_a_proxy_that_does_not_answer(
    proxy, client, failure, expected, status
):
    proxy.failure = failure

    with pytest.raises(expected) as error:
        await client.embed_query("Question")

    assert error.value.status_code == status
    assert error.value.__cause__ is failure


async def should_log_a_failure_with_its_context_and_without_the_text(
    proxy, client, caplog
):
    proxy.status = 503

    with (
        caplog.at_level(logging.WARNING, logger=litellm_embeddings_service.__name__),
        pytest.raises(EmbeddingUnavailableError),
    ):
        await client.embed_query(SECRET_TEXT)

    [record] = caplog.records
    message = record.getMessage()
    assert record.levelno == logging.WARNING
    assert "model=embeddinggemma-2" in message
    assert "error_code=EMBEDDING_UNAVAILABLE" in message
    assert "'upstream_status': 503" in message
    assert SECRET_TEXT not in message


async def should_log_a_successful_request_at_debug_level_only(proxy, client, caplog):
    with caplog.at_level(logging.DEBUG, logger=litellm_embeddings_service.__name__):
        await client.embed_query(SECRET_TEXT)

    [record] = caplog.records
    assert record.levelno == logging.DEBUG
    assert "embeddinggemma-2" in record.getMessage()
    assert SECRET_TEXT not in record.getMessage()


async def should_close_the_connection_and_reconnect_on_next_use(proxy, client):
    await client.embed_query("before close")
    await client.close()
    await client.embed_query("after close")

    assert proxy.connections == 2


async def should_close_without_connecting_when_unused(proxy, client):
    await client.close()

    assert proxy.connections == 0


async def should_trace_each_request_without_its_texts(client, proxy, spans):
    await client.embed_documents([SECRET_TEXT, "b", "c"])

    traced = [(span.name, dict(span.attributes)) for span in spans.get_finished_spans()]
    expected = {
        "gen_ai.operation.name": "embeddings",
        "gen_ai.request.model": "embeddinggemma-2",
        "gen_ai.embeddings.dimension.count": MODEL_DIMENSIONS,
    }
    assert traced == [
        ("embeddings embeddinggemma-2", expected | {"embeddings.input_count": 2}),
        ("embeddings embeddinggemma-2", expected | {"embeddings.input_count": 1}),
    ]


async def should_trace_a_failed_request_without_its_texts(client, proxy, spans):
    proxy.status = 500

    with pytest.raises(EmbeddingError):
        await client.embed_query(SECRET_TEXT)

    [span] = spans.get_finished_spans()
    assert span.attributes["error.type"] == "EmbeddingError"
    assert SECRET_TEXT not in span.to_json()
