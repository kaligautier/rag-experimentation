"""Regression tests for the query embedding passed to vector search."""

from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from opentelemetry.trace import StatusCode

from app.config.settings import settings
from app.ports.rag import EmbeddingsServicePort
from app.services.rag.interrogation_service import InterrogationService
from app.services.rag.models import Document, MediaType, SearchHit, SearchParameters
from app.utils.error import DomainNotFoundError, EmbeddingSchemaMismatchError
from test.unit.fakes import fake_unit_of_work


@pytest.mark.parametrize(
    ("options", "expected_dimensions"),
    [
        ({}, 768),
        ({"top_k": 3, "similarity_threshold": 0.75}, 768),
        ({"embedding_dimensions": 256}, 256),
        ({"media_type": MediaType.IMAGE}, 768),
    ],
)
async def should_forward_query_embedding_and_search_options(
    options, expected_dimensions
):
    query = "What is the return policy?"
    embedding = [2.0, 1.0] + [0.0] * 382
    hit = SearchHit(
        document_id=uuid4(),
        chunk_id=uuid4(),
        chunk_content="You can return items within 30 days.",
        similarity_score=0.9,
        document_title="Return policy",
        chunk_index=2,
    )

    parameters = SearchParameters(query=query, **options)
    uow = fake_unit_of_work()
    uow.rag.search.return_value = [hit]

    async def embed_query(text: str, dimensions: int | None = None) -> list[float]:
        # The pooled connection is released during the call.
        uow.rollback.assert_awaited_once()
        return embedding

    embeddings = AsyncMock(spec=EmbeddingsServicePort)
    embeddings.embed_query.side_effect = embed_query
    service = InterrogationService(uow, embeddings, settings.rag)

    results = await service.search(parameters)

    assert results == [hit]
    uow.require_embedding_schema.assert_awaited_once()
    uow.rag.find_documents_of_other_models.assert_awaited_once_with(
        settings.rag.EMBEDDING_MODEL
    )
    embeddings.embed_query.assert_awaited_once_with(
        query, dimensions=expected_dimensions
    )
    uow.rag.search.assert_awaited_once_with(parameters, embedding)


def should_take_the_default_search_parameters_from_the_settings(monkeypatch):
    monkeypatch.setenv("RAG_TOP_K", "2")
    monkeypatch.setenv("RAG_SIMILARITY_THRESHOLD", "0.9")

    parameters = SearchParameters(query="query")

    assert (parameters.top_k, parameters.similarity_threshold) == (2, 0.9)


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
