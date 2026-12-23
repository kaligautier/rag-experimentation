"""The search tool answers like the API and tells the model what it got wrong."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock
from uuid import UUID

import pytest

from app import dependencies
from app.components.tools.custom.search_documents import search_documents
from app.services.rag.models import ChunkMetadata, MediaType, SearchHit
from test.unit.fakes import fake_unit_of_work

DOCUMENT_ID = UUID(int=1)
CHUNK_ID = UUID(int=2)


@pytest.fixture
def uow(monkeypatch):
    uow = fake_unit_of_work()

    @asynccontextmanager
    async def open_unit_of_work():
        yield uow

    monkeypatch.setattr(dependencies, "open_unit_of_work", open_unit_of_work)
    monkeypatch.setattr(dependencies, "get_embeddings_client", AsyncMock)
    return uow


async def should_return_json_results(uow):
    uow.rag.search.return_value = [
        SearchHit(
            document_id=DOCUMENT_ID,
            chunk_id=CHUNK_ID,
            chunk_content="16 stages.",
            similarity_score=0.87654,
            document_title="GR20",
            chunk_index=3,
            metadata=ChunkMetadata(header_path="/GR20/", section_title="Route"),
            matched_chunk_ids=[CHUNK_ID],
        )
    ]

    result = await search_documents("How many stages?")

    parameters, _ = uow.rag.search.await_args.args
    assert parameters.media_type == MediaType.TEXT
    assert result == {
        "status": "success",
        "query": "How many stages?",
        "embedding_dimensions": 768,
        "result_count": 1,
        "results": [
            {
                "document_id": str(DOCUMENT_ID),
                "document_title": "GR20",
                "chunk_id": str(CHUNK_ID),
                "chunk_index": 3,
                "similarity_score": 0.877,
                "content": "16 stages.",
                "metadata": {
                    "header_path": "/GR20/",
                    "section_title": "Route",
                    "header_level": None,
                },
                "hierarchy": {
                    "parent_id": None,
                    "child_ids": [],
                    "level": 0,
                    "token_count": 0,
                },
                "matched_chunk_ids": [str(CHUNK_ID)],
                "score_type": "cosine",
            }
        ],
    }


async def should_take_the_settings_for_what_the_model_leaves_out(uow, monkeypatch):
    monkeypatch.setenv("RAG_TOP_K", "2")
    monkeypatch.setenv("RAG_SIMILARITY_THRESHOLD", "0.9")
    uow.rag.search.return_value = []

    await search_documents("Question", embedding_dimensions=256)

    parameters, _ = uow.rag.search.await_args.args
    assert (parameters.top_k, parameters.similarity_threshold) == (2, 0.9)
    assert parameters.compared_dimensions == 256


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"query": "  "}, "query: "),
        ({"query": "Question", "top_k": 0}, "top_k: "),
        ({"query": "Question", "embedding_dimensions": 769}, "embedding_dimensions: "),
    ],
)
async def should_name_the_wrong_argument(uow, arguments, message):
    result = await search_documents(**arguments)

    assert (result["status"], result["error_code"]) == ("error", "INVALID_INPUT")
    assert result["error"].startswith(message)
    uow.rag.search.assert_not_awaited()
