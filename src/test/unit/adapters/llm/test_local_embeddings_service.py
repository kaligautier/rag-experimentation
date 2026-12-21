"""Local embedding requests keep prefixes, order, dimensions and vector validity."""

import json
import math
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

from app.adapters.llm import local_embeddings_service
from app.utils.error import ConfigurationError, EmbeddingError

MODEL_DIMENSIONS = 8


@pytest.fixture
def local_server(monkeypatch):
    """A fake OpenAI-compatible server and the settings pointing to it."""
    server = SimpleNamespace(requests=[], creations=[], vectors={}, status=200)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        server.requests.append((request.url.path, body))
        if server.status != 200:
            return httpx.Response(server.status, json={"error": body["input"]})
        vector = server.vectors.get(
            body["input"], [3.0, 4.0] + [0.0] * (MODEL_DIMENSIONS - 2)
        )
        return httpx.Response(200, json={"data": [{"embedding": vector}]})

    real_client = httpx.AsyncClient

    def create_client(**kwargs):
        server.creations.append(kwargs)
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(local_embeddings_service.httpx, "AsyncClient", create_client)
    monkeypatch.setattr(
        local_embeddings_service.LocalEmbeddingsClient, "_instance", None
    )
    monkeypatch.setattr(
        local_embeddings_service.LocalEmbeddingsClient, "_client", None, raising=False
    )
    monkeypatch.setattr(
        local_embeddings_service,
        "settings",
        SimpleNamespace(
            LITELLM_API_BASE="",
            LITELLM_API_KEY=None,
            rag=SimpleNamespace(
                EMBEDDING_PROVIDER="local",
                EMBEDDING_MODEL="embeddinggemma-2",
                EMBEDDING_DIMENSIONS=MODEL_DIMENSIONS,
                EMBEDDING_BATCH_SIZE=2,
                EMBEDDING_API_BASE="http://embedding.test/v1/",
                EMBEDDING_API_KEY=None,
                EMBEDDING_QUERY_PREFIX="query: ",
                EMBEDDING_DOCUMENT_PREFIX="document: ",
            ),
        ),
    )
    return server


async def should_create_http_client_lazily_and_reuse_it(local_server):
    client = local_embeddings_service.LocalEmbeddingsClient()

    assert local_server.creations == []
    await client.embed_query("First question")
    await client.embed_query("Second question")
    assert len(local_server.creations) == 1
    assert local_server.creations[0]["base_url"] == "http://embedding.test/v1"
    assert local_server.creations[0]["headers"] == {}


async def should_reuse_the_agent_proxy_when_the_provider_is_litellm(
    local_server, monkeypatch
):
    fake = local_embeddings_service.settings
    monkeypatch.setattr(fake.rag, "EMBEDDING_PROVIDER", "litellm")
    monkeypatch.setattr(fake, "LITELLM_API_BASE", "https://proxy.test/v1/")
    monkeypatch.setattr(fake, "LITELLM_API_KEY", SecretStr("proxy-key"))

    await local_embeddings_service.LocalEmbeddingsClient().embed_query("Question")

    assert local_server.creations[0]["base_url"] == "https://proxy.test/v1"
    assert local_server.creations[0]["headers"] == {"Authorization": "Bearer proxy-key"}


async def should_require_the_proxy_address_when_the_provider_is_litellm(
    local_server, monkeypatch
):
    monkeypatch.setattr(
        local_embeddings_service.settings.rag, "EMBEDDING_PROVIDER", "litellm"
    )

    with pytest.raises(ConfigurationError, match="LITELLM_API_BASE"):
        await local_embeddings_service.LocalEmbeddingsClient().embed_query("Question")


async def should_send_the_proxy_key_as_a_bearer_header(local_server, monkeypatch):
    monkeypatch.setattr(
        local_embeddings_service.settings.rag,
        "EMBEDDING_API_KEY",
        SecretStr("test-key"),
    )

    await local_embeddings_service.LocalEmbeddingsClient().embed_query("Question")

    assert local_server.creations[0]["headers"] == {"Authorization": "Bearer test-key"}


async def should_post_the_prefixed_question_to_the_embeddings_endpoint(local_server):
    result = await local_embeddings_service.LocalEmbeddingsClient().embed_query(
        "What is GR20?"
    )

    assert local_server.requests == [
        (
            "/v1/embeddings",
            {"model": "embeddinggemma-2", "input": "query: What is GR20?"},
        )
    ]
    assert result == pytest.approx([0.6, 0.8] + [0.0] * (MODEL_DIMENSIONS - 2))


async def should_prefix_documents_and_preserve_their_order(local_server):
    texts = ["first", "second", "third"]
    for position, text in enumerate(texts):
        vector = [0.0] * MODEL_DIMENSIONS
        vector[position] = 2.0
        local_server.vectors[f"document: {text}"] = vector

    results = await local_embeddings_service.LocalEmbeddingsClient().embed_documents(
        texts
    )

    assert [result.index(1.0) for result in results] == [0, 1, 2]
    assert {body["input"] for _, body in local_server.requests} == {
        "document: first",
        "document: second",
        "document: third",
    }


async def should_keep_a_normalized_prefix_when_fewer_dimensions_are_requested(
    local_server,
):
    local_server.vectors["query: short"] = [3.0, 4.0, 12.0] + [1.0] * (
        MODEL_DIMENSIONS - 3
    )

    result = await local_embeddings_service.LocalEmbeddingsClient().embed_query(
        "short", dimensions=2
    )

    assert result == pytest.approx([0.6, 0.8])
    assert math.hypot(*result) == pytest.approx(1.0)


async def should_reject_a_model_with_fewer_dimensions_than_configured(local_server):
    local_server.vectors["query: narrow"] = [1.0] * (MODEL_DIMENSIONS - 1)

    with pytest.raises(EmbeddingError) as error:
        await local_embeddings_service.LocalEmbeddingsClient().embed_query("narrow")

    assert error.value.details == {
        "requested": MODEL_DIMENSIONS,
        "returned": MODEL_DIMENSIONS - 1,
    }


@pytest.mark.parametrize(
    "vector",
    [
        [0.0] * MODEL_DIMENSIONS,
        [float("nan")] + [1.0] * (MODEL_DIMENSIONS - 1),
        ["1.0"] * MODEL_DIMENSIONS,
    ],
)
async def should_reject_unusable_vectors(local_server, vector):
    local_server.vectors["query: bad"] = vector

    with pytest.raises(EmbeddingError):
        await local_embeddings_service.LocalEmbeddingsClient().embed_query("bad")


async def should_report_server_failures_without_the_input_text(local_server):
    local_server.status = 500

    with pytest.raises(EmbeddingError) as error:
        await local_embeddings_service.LocalEmbeddingsClient().embed_query(
            "confidential question"
        )

    assert "confidential" not in str(error.value)


async def should_reject_a_non_positive_batch_size(local_server):
    with pytest.raises(ConfigurationError):
        await local_embeddings_service.LocalEmbeddingsClient().embed_documents(
            ["text"], batch_size=0
        )


async def should_close_the_transport_and_reopen_on_next_use(local_server):
    client = local_embeddings_service.LocalEmbeddingsClient()

    await client.close()
    await client.embed_query("before close")
    await client.close()
    await client.embed_query("after close")

    assert len(local_server.creations) == 2
