"""Regression tests for the query embedding passed to vector search."""

from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from opentelemetry.trace import StatusCode

from app.config.settings import RagSettings, settings
from app.ports.rag import EmbeddingsServicePort
from app.services.rag.interrogation_service import InterrogationService
from app.services.rag.models import Document, MediaType, SearchHit, SearchParameters
from app.utils.error import (
    ConfigurationError,
    DomainNotFoundError,
    EmbeddingSchemaMismatchError,
)
from test.unit.fakes import fake_unit_of_work


@pytest.mark.parametrize(
    ("options", "dimensions"),
    [
        ({}, 768),
        ({"top_k": 3, "similarity_threshold": 0.75}, 768),
        # Zero is a choice too: the threshold of the settings does not replace it.
        ({"similarity_threshold": 0.0}, 768),
        ({"media_type": MediaType.IMAGE, "domain": "gr20"}, 768),
        ({}, 256),
    ],
)
async def should_forward_query_embedding_and_search_options(options, dimensions):
    query = "What is the return policy?"
    embedding = [2.0, 1.0] + [0.0] * (dimensions - 2)
    hit = SearchHit(
        document_id=uuid4(),
        chunk_id=uuid4(),
        chunk_content="You can return items within 30 days.",
        similarity_score=0.9,
        document_title="Return policy",
        chunk_index=2,
    )

    parameters = SearchParameters(
        query=query,
        embedding_dimensions=None if dimensions == 768 else dimensions,
        **options,
    )
    uow = fake_unit_of_work()
    uow.rag.search.return_value = [hit]

    async def embed_query(text: str, dimensions: int | None = None) -> list[float]:
        # The pooled connection is released during the call.
        uow.rollback.assert_awaited_once()
        return embedding

    embeddings = AsyncMock(spec=EmbeddingsServicePort)
    embeddings.embed_query.side_effect = embed_query
    config = RagSettings(TOP_K=2, SIMILARITY_THRESHOLD=0.9)
    service = InterrogationService(uow, embeddings, config)

    results = await service.search(parameters)

    assert results == [hit]
    uow.require_embedding_schema.assert_awaited_once()
    uow.rag.find_documents_of_other_models.assert_awaited_once_with(
        config.EMBEDDING_MODEL
    )
    embeddings.embed_query.assert_awaited_once_with(query, dimensions=dimensions)
    defaults = {
        "top_k": 2,
        "similarity_threshold": 0.9,
        "media_type": None,
        "domain": None,
    }
    uow.rag.search.assert_awaited_once_with(embedding, **(defaults | options))


async def should_not_compare_a_vector_of_another_size_than_asked():
    embeddings, uow = AsyncMock(spec=EmbeddingsServicePort), fake_unit_of_work()
    embeddings.embed_query.return_value = [1.0] * 128
    service = InterrogationService(uow, embeddings, settings.rag)

    with pytest.raises(ConfigurationError) as error:
        await service.search(SearchParameters(query="What is the return policy?"))

    assert error.value.details == {"embedding": 128, "requested": 768}
    uow.rag.search.assert_not_awaited()


async def should_refuse_to_search_the_vectors_of_another_model():
    embeddings, uow = AsyncMock(spec=EmbeddingsServicePort), fake_unit_of_work()
    blocking = Document(
        title="Return policy",
        uri="policy.md",
        mime_type="text/markdown",
        content_hash="0",
        embedding_model="previous-model",
    )
    uow.rag.find_documents_of_other_models.return_value = [blocking]
    service = InterrogationService(uow, embeddings, settings.rag)

    with pytest.raises(EmbeddingSchemaMismatchError) as error:
        await service.search(SearchParameters(query="What is the return policy?"))

    assert error.value.details == {
        "stored": "previous-model",
        "expected": settings.rag.EMBEDDING_MODEL,
        "document_ids": [str(blocking.id)],
    }
    embeddings.embed_query.assert_not_awaited()


async def should_refuse_an_unknown_domain_before_embedding_the_question():
    embeddings, uow = AsyncMock(spec=EmbeddingsServicePort), fake_unit_of_work()
    uow.rag.require_domain.side_effect = DomainNotFoundError()
    service = InterrogationService(uow, embeddings, settings.rag)

    with pytest.raises(DomainNotFoundError):
        await service.search(SearchParameters(query="Where is it?", domain="gr2o"))

    uow.rag.require_domain.assert_awaited_once_with("gr2o")
    embeddings.embed_query.assert_not_awaited()


@pytest.mark.parametrize("dimensions", [0, 127, 769])
def should_reject_invalid_search_dimensions(dimensions):
    with pytest.raises(ValueError, match="embedding_dimensions"):
        SearchParameters(query="query", embedding_dimensions=dimensions)


async def should_describe_the_search_in_its_spans(spans):
    uow = fake_unit_of_work()
    uow.rag.search.return_value = [
        SearchHit(
            document_id=uuid4(),
            chunk_id=uuid4(),
            chunk_content="You can return items within 30 days.",
            similarity_score=0.9,
            document_title="Return policy",
            chunk_index=2,
        )
    ]
    embeddings = AsyncMock(spec=EmbeddingsServicePort)
    embeddings.embed_query.return_value = [0.0] * 768
    service = InterrogationService(uow, embeddings, settings.rag)

    await service.search(
        SearchParameters(
            query="Return policy?",
            top_k=3,
            similarity_threshold=0.5,
            domain="shop",
            hierarchical=False,
        )
    )

    attributes = {
        span.name: dict(span.attributes) for span in spans.get_finished_spans()
    }
    assert attributes == {
        "rag.vector_search": {"rag.result_count": 1},
        "rag.search": {
            "rag.top_k": 3,
            "rag.similarity_threshold": 0.5,
            "rag.hierarchical": False,
            "rag.domain": "shop",
            "rag.result_count": 1,
            "rag.best_similarity": 0.9,
        },
    }


async def should_trace_the_options_that_come_from_the_settings(spans):
    uow = fake_unit_of_work()
    uow.rag.search.return_value = []
    embeddings = AsyncMock(spec=EmbeddingsServicePort)
    embeddings.embed_query.return_value = [0.0] * 768
    config = RagSettings(TOP_K=2, SIMILARITY_THRESHOLD=0.9)

    await InterrogationService(uow, embeddings, config).search(
        SearchParameters(query="Return policy?")
    )

    [span] = [s for s in spans.get_finished_spans() if s.name == "rag.search"]
    assert span.attributes["rag.top_k"] == 2
    assert span.attributes["rag.similarity_threshold"] == 0.9


async def should_mark_a_failed_search_without_quoting_the_question(spans):
    query = "Return policy?"
    embeddings = AsyncMock(spec=EmbeddingsServicePort)
    embeddings.embed_query.side_effect = RuntimeError(f"cannot embed {query}")
    service = InterrogationService(fake_unit_of_work(), embeddings, settings.rag)

    with pytest.raises(RuntimeError):
        await service.search(SearchParameters(query=query))

    [span] = spans.get_finished_spans()
    assert span.name == "rag.search"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes["error.type"] == "RuntimeError"
    assert query not in span.to_json()
