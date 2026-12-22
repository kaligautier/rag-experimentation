"""Regression coverage for repeated uploads of the same document."""

import hashlib
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from app.config.settings import settings
from app.services.rag.embedding_space import current_embedding_space
from app.services.rag.indexation_service import IndexationService
from app.services.rag.models import Document, DocumentStatus, ParsedChunk


async def should_reuse_an_indexed_document_without_reembedding(monkeypatch):
    content = b"# GR20\nDocument already indexed."
    document = Document(
        title="GR20",
        uri="gr20.md",
        mime_type="text/markdown",
        content_hash=hashlib.sha256(content).hexdigest(),
        status=DocumentStatus.INDEXED,
        chunk_count=26,
        metadata=current_embedding_space(),
    )
    repository = AsyncMock()
    repository.get_document_by_hash.return_value = document
    embeddings = AsyncMock()
    embeddings.embed_documents.side_effect = AssertionError("Must reuse stored chunks")
    monkeypatch.setattr(
        "app.services.rag.indexation_service.get_storage", lambda: Mock()
    )
    monkeypatch.setattr(
        "app.services.rag.indexation_service.get_chunker", lambda: AsyncMock()
    )
    session = AsyncMock()
    session.scalar.return_value = f"vector({settings.rag.EMBEDDING_DIMENSIONS})"
    service = IndexationService(embeddings, repository, session)

    result = await service.index_document(
        content, title="New upload title", mime_type="text/markdown", filename="gr20.md"
    )

    assert result.document.id == document.id
    assert result.created is False
    assert result.chunk_count == 26
    assert result.embedding_time_ms == 0


@pytest.mark.parametrize(
    "previous",
    [
        {"embedding_model": "previous-model"},
        {"embedding_document_prefix": "passage: "},
        # Indexed before the model was recorded.
        {},
    ],
)
async def should_embed_again_when_the_embedding_settings_changed(monkeypatch, previous):
    content = b"# GR20\nDocument already indexed."
    content_hash = hashlib.sha256(content).hexdigest()
    document_id = uuid4()
    document = Document(
        id=document_id,
        title="GR20",
        uri="gr20.md",
        mime_type="text/markdown",
        content_hash=content_hash,
        status=DocumentStatus.INDEXED,
        chunk_count=1,
        metadata={"storage_key": f"{document_id}/{content_hash}/gr20.md", **previous},
    )
    repository = AsyncMock()
    repository.get_document_by_hash.return_value = document
    repository.update_document.side_effect = lambda updated: updated
    storage = AsyncMock()
    storage.get.return_value = content
    chunker = AsyncMock()
    chunker.split.return_value = [ParsedChunk(content=content.decode())]
    monkeypatch.setattr(
        "app.services.rag.indexation_service.get_storage", lambda: storage
    )
    monkeypatch.setattr(
        "app.services.rag.indexation_service.get_chunker", lambda: chunker
    )
    session = AsyncMock()
    session.scalar.return_value = f"vector({settings.rag.EMBEDDING_DIMENSIONS})"

    async def embed_documents(texts):
        # The pooled connection is released during the call.
        session.rollback.assert_awaited_once()
        return [[1.0] + [0.0] * (settings.rag.EMBEDDING_DIMENSIONS - 1) for _ in texts]

    embeddings = AsyncMock()
    embeddings.embed_documents.side_effect = embed_documents
    service = IndexationService(embeddings, repository, session)

    result = await service.index_document(
        content, title="GR20", mime_type="text/markdown", filename="gr20.md"
    )

    assert result.document.id == document_id
    assert result.created is False
    assert result.document.metadata.items() >= current_embedding_space().items()
    repository.replace_chunks.assert_awaited_once()


async def should_reject_oversized_content_before_database_or_embeddings(monkeypatch):
    monkeypatch.setenv("RAG_MAX_UPLOAD_BYTES", "8")
    repository = AsyncMock()
    embeddings = AsyncMock()
    session = AsyncMock()
    monkeypatch.setattr(
        "app.services.rag.indexation_service.get_storage", lambda: Mock()
    )
    monkeypatch.setattr(
        "app.services.rag.indexation_service.get_chunker", lambda: AsyncMock()
    )
    service = IndexationService(embeddings, repository, session)

    with pytest.raises(ValueError, match="maximum upload size"):
        await service.index_document(
            b"123456789",
            title="oversized.md",
            mime_type="text/markdown",
            filename="oversized.md",
        )

    session.scalar.assert_not_awaited()
    repository.get_document_by_hash.assert_not_awaited()
    embeddings.embed_documents.assert_not_awaited()


async def should_reject_too_many_chunks_before_embeddings(monkeypatch):
    monkeypatch.setenv("RAG_MAX_CHUNKS_PER_DOC", "1")
    repository = AsyncMock()
    repository.get_document_by_hash.return_value = None
    embeddings = AsyncMock()
    session = AsyncMock()
    session.scalar.return_value = f"vector({settings.rag.EMBEDDING_DIMENSIONS})"
    chunker = AsyncMock()
    chunker.split.return_value = [
        ParsedChunk(content="# First\nBody"),
        ParsedChunk(content="# Second\nBody"),
    ]
    monkeypatch.setattr(
        "app.services.rag.indexation_service.get_storage", lambda: Mock()
    )
    monkeypatch.setattr(
        "app.services.rag.indexation_service.get_chunker", lambda: chunker
    )
    service = IndexationService(embeddings, repository, session)

    with pytest.raises(ValueError, match="maximum chunk count"):
        await service.index_document(
            b"# First\nBody\n# Second\nBody",
            title="many-sections.md",
            mime_type="text/markdown",
            filename="many-sections.md",
        )

    embeddings.embed_documents.assert_not_awaited()
    repository.create_document.assert_not_awaited()
