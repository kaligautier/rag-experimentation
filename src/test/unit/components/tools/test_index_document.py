"""Exercise the JSON tool boundary with the real indexing service."""

import hashlib
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from google.adk.tools import FunctionTool

from app import dependencies
from app.adapters.storage.object_storage import LocalFileStorageAdapter
from app.components.tools.custom.index_document import index_document
from app.config.settings import settings
from app.services.rag.embedding_space import index_settings
from app.services.rag.models import Document, DocumentStatus
from test.unit.fakes import fake_unit_of_work


@pytest.fixture
def uow(monkeypatch, tmp_path):
    """Replace the database, the model and the storage where they are chosen."""
    uow = fake_unit_of_work()
    embeddings = AsyncMock()
    embeddings.embed_documents.side_effect = lambda texts: [[1.0] for _ in texts]
    storage = LocalFileStorageAdapter(str(tmp_path))

    @asynccontextmanager
    async def open_unit_of_work():
        yield uow

    monkeypatch.setattr(dependencies, "open_unit_of_work", open_unit_of_work)
    monkeypatch.setattr(dependencies, "get_embeddings_client", lambda: embeddings)
    monkeypatch.setattr(dependencies, "get_storage", lambda: storage)
    return uow


def indexed_document(**fields) -> Document:
    return Document(
        title="guide.md",
        uri="guide.md",
        mime_type="text/markdown",
        content_hash="0",
        status=DocumentStatus.INDEXED,
        chunk_count=3,
        **fields,
    )


async def should_say_that_a_known_content_changed_nothing(uow, mock_tool_context):
    uow.rag.get_document_by_hash.return_value = indexed_document(
        **index_settings(settings.rag, is_media=False)
    )

    result = await index_document("guide.md", "# Guide\nText.", mock_tool_context)

    assert result["status"] == "success"
    assert result["message"].endswith("already indexed; nothing changed")


async def should_say_that_a_stale_document_was_indexed_again(uow, mock_tool_context):
    stale = indexed_document()
    uow.rag.get_document_by_hash.return_value = stale
    uow.rag.get_document_header.return_value = stale

    result = await index_document("guide.md", "# Guide\nText.", mock_tool_context)

    assert result["message"] == "Indexed 'guide.md' again: 1 chunks, in no domain"


async def should_index_in_the_domain_of_the_session(uow, mock_tool_context):
    mock_tool_context.state["domain"] = "gr20"
    args = {"title": "guide.md", "content": "# Guide\nText."}
    tool = FunctionTool(index_document)

    result = await tool.run_async(args=args, tool_context=mock_tool_context)

    document = uow.rag.create_document.call_args.args[0]
    assert document.domain == "gr20"
    assert result["message"].endswith("in the domain 'gr20'")

    uow.rag.get_document_by_hash.return_value = document
    result = await tool.run_async(args=args, tool_context=mock_tool_context)

    assert result["message"].endswith("already indexed; it is in 'gr20'")


async def should_index_json_markdown_and_enforce_utf8_byte_limit(
    uow, monkeypatch, tmp_path, mock_tool_context
):
    content = "# Été\nRandonnée à vélo."
    raw = content.encode("utf-8")
    tool = FunctionTool(index_document)
    args = {"title": "été.md", "content": content}
    result = await tool.run_async(args=args, tool_context=mock_tool_context)

    assert result["status"] == "success"
    # The model must not claim a domain that the user named in the message.
    assert result["message"].endswith("in no domain")
    document = uow.rag.create_document.call_args.args[0]
    assert document.content_hash == hashlib.sha256(raw).hexdigest()
    assert next(tmp_path.rglob("été.md")).read_bytes() == raw
    uow.commit.assert_awaited_once()

    monkeypatch.setattr(settings.rag, "MAX_UPLOAD_BYTES", len(content))
    uow.commit.reset_mock()
    result = await tool.run_async(args=args, tool_context=mock_tool_context)

    assert result["status"] == "error"
    assert "maximum upload size" in result["error"]
    uow.commit.assert_not_awaited()
