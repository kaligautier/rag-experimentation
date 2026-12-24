"""The search tool answers in few tokens and tells the model what it got wrong."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
from google.adk.tools import FunctionTool

from app import dependencies
from app.adapters.parsing.chunker import HierarchicalChunker
from app.components.tools.custom.search_documents import search_documents
from app.models.rag import AgentPassage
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


def hit(chunk_id=CHUNK_ID, **fields):
    return SearchHit(
        document_id=DOCUMENT_ID,
        chunk_id=chunk_id,
        chunk_content="16 stages.",
        similarity_score=0.87654,
        document_title="GR20",
        chunk_index=3,
        matched_chunk_ids=[chunk_id],
        **fields,
    )


async def should_return_only_what_the_agent_needs(uow):
    uow.rag.search.return_value = [
        hit(
            metadata=ChunkMetadata(
                header_path="/GR20/Conseils Pratiques/",
                section_title="Refuges",
                header_level=3,
            )
        ),
        hit(chunk_id=UUID(int=3)),
    ]

    result = await search_documents("How many stages?")

    parameters, _ = uow.rag.search.await_args.args
    assert parameters.media_type == MediaType.TEXT
    assert result == {
        "status": "success",
        "result_count": 2,
        "results": [
            {
                "document": "GR20",
                "section": "/GR20/Conseils Pratiques/Refuges",
                "content": "16 stages.",
            },
            # A text without any heading has no section.
            {"document": "GR20", "content": "16 stages."},
        ],
    }


@pytest.mark.parametrize(
    ("markdown", "section"),
    [
        ("# Guide\n\n## CI/CD\n\n### Secrets\n\nText.", "/Guide/CI/CD/Secrets"),
        (
            "# Réunions\n\n## 23/12/2026\n\n### Décisions\n\nText.",
            "/Réunions/23/12/2026/Décisions",
        ),
        ("# Guide\n\n## CI/CD\n\nText.", "/Guide/CI/CD"),
        ("# Guide\n\nText.", "/Guide"),
    ],
)
async def should_keep_the_titles_that_hold_a_slash_whole(uow, markdown, section):
    leaf = (await HierarchicalChunker().split(markdown))[-1]
    uow.rag.search.return_value = [hit(metadata=leaf.metadata)]

    result = await search_documents("Question")

    assert result["results"][0]["section"] == section


@pytest.mark.parametrize(
    ("header_path", "section_title", "section"),
    [
        ("/GR20", "Refuges", "/GR20/Refuges"),
        ("/GR20/", None, "/GR20/"),
        ("", "GR20", "/GR20"),
        ("", None, None),
        ("/", "", None),
    ],
)
def should_join_any_stored_path_to_the_title(header_path, section_title, section):
    metadata = ChunkMetadata(header_path=header_path, section_title=section_title)

    assert AgentPassage.of(hit(metadata=metadata)).section == section


def should_offer_the_model_only_the_query_and_the_number_of_results():
    declaration = FunctionTool(search_documents)._get_declaration()

    schema = declaration.parameters_json_schema or declaration.parameters.model_dump()
    assert set(schema["properties"]) == {"query", "top_k"}


async def should_take_the_settings_for_what_the_model_leaves_out(uow, monkeypatch):
    monkeypatch.setenv("RAG_TOP_K", "2")
    monkeypatch.setenv("RAG_SIMILARITY_THRESHOLD", "0.9")
    uow.rag.search.return_value = []

    await search_documents("Question")

    parameters, _ = uow.rag.search.await_args.args
    assert (parameters.top_k, parameters.similarity_threshold) == (2, 0.9)
    assert parameters.compared_dimensions == 768
    assert parameters.hierarchical is True


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"query": "  "}, "query: "),
        ({"query": "Question", "top_k": 0}, "top_k: "),
    ],
)
async def should_name_the_wrong_argument(uow, arguments, message):
    result = await search_documents(**arguments)

    assert (result["status"], result["error_code"]) == ("error", "INVALID_INPUT")
    assert result["error"].startswith(message)
    uow.rag.search.assert_not_awaited()
