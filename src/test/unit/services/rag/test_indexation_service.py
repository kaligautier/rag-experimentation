"""Regression coverage for repeated uploads of the same document."""

import asyncio
import hashlib
from unittest.mock import AsyncMock, Mock

import pytest

from app.adapters.parsing.extractors import get_extractor
from app.config.settings import RagSettings
from app.ports.rag import EmbeddingsServicePort, ObjectStoragePort, TextChunkerPort
from app.services.rag.embedding_space import embedding_space, was_embedded_with
from app.services.rag.indexation_service import IndexationService
from app.services.rag.models import (
    Document,
    DocumentStatus,
    MediaType,
    ParsedChunk,
)
from app.utils.error import (
    DocumentLimitError,
    DocumentNotFoundError,
    DocumentNotIndexedError,
    EmptyDocumentError,
    InvalidInputError,
    UnsupportedDocumentError,
)
from test.unit.fakes import fake_unit_of_work

TEXT = "# GR20\nDocument already indexed."
CONTENT = TEXT.encode()
UPLOAD = {"title": "GR20", "mime_type": "text/markdown", "filename": "gr20.md"}


class Indexing:
    """The service, with a double for each of its ports."""

    def __init__(self, sections=(TEXT,), **config):
        self.uow = fake_unit_of_work()
        self.embeddings = AsyncMock(spec=EmbeddingsServicePort)
        self.embeddings.embed_documents.side_effect = lambda texts: [
            [1.0] for _ in texts
        ]
        self.embeddings.embed_media.return_value = [2.0]
        self.storage = AsyncMock(spec=ObjectStoragePort)
        self.storage.get.side_effect = FileNotFoundError
        self.chunker = AsyncMock(spec=TextChunkerPort)
        self.chunker.split.return_value = [ParsedChunk(content=s) for s in sections]
        self.select_extractor = Mock(side_effect=get_extractor)
        self.config = RagSettings(**config)
        self.service = IndexationService(
            uow=self.uow,
            embeddings=self.embeddings,
            storage=self.storage,
            select_extractor=self.select_extractor,
            chunker=self.chunker,
            config=self.config,
        )


def stored_document(**fields) -> Document:
    return Document(
        **{
            "title": "GR20",
            "uri": "gr20.md",
            "mime_type": "text/markdown",
            "content_hash": hashlib.sha256(CONTENT).hexdigest(),
            "status": DocumentStatus.INDEXED,
            "chunk_count": 26,
            **fields,
        }
    )


async def should_commit_a_new_document_with_its_source():
    indexing = Indexing()

    async def commit():
        # The source is in place, and can still be removed if this fails.
        indexing.storage.put.assert_awaited_once()

    indexing.uow.commit.side_effect = commit

    result = await indexing.service.index_document(CONTENT, **UPLOAD)

    document = result.document
    key = f"{document.id}/{document.content_hash}/gr20.md"
    assert result.created is True
    assert (document.status, document.uri) == (DocumentStatus.INDEXED, "file://gr20.md")
    assert was_embedded_with(indexing.config, document)
    assert (document.leaf_count, document.storage_key) == (1, key)
    indexing.storage.put.assert_awaited_once_with(key, CONTENT)
    indexing.uow.commit.assert_awaited_once()
    document_id, [chunk] = indexing.uow.rag.add_chunks.await_args.args
    assert document_id == chunk.document_id == document.id
    assert (chunk.content, chunk.embedding) == (TEXT, [1.0])


async def should_index_an_image_as_one_chunk_embedded_from_its_file():
    indexing = Indexing()
    image = b"\x89PNG\r\n\x1a\npixels"

    async def embed_media(content, mime_type):
        # The pooled connection is released during the call.
        indexing.uow.rollback.assert_awaited_once()
        return [2.0]

    indexing.embeddings.embed_media.side_effect = embed_media

    result = await indexing.service.index_document(
        image, title="Campsite", filename="camp.PNG"
    )

    assert result.document.mime_type == "image/png"
    assert (result.chunk_count, result.document.leaf_count) == (1, 1)
    indexing.embeddings.embed_media.assert_awaited_once_with(image, "image/png")
    indexing.embeddings.embed_documents.assert_not_awaited()
    _, [chunk] = indexing.uow.rag.add_chunks.await_args.args
    assert (chunk.content, chunk.media_type) == ("Campsite", MediaType.IMAGE)
    assert chunk.embedding == [2.0]


async def should_refuse_a_file_that_is_not_the_image_it_claims_to_be():
    indexing = Indexing()

    with pytest.raises(UnsupportedDocumentError):
        await indexing.service.index_document(CONTENT, "Campsite", filename="camp.png")

    indexing.embeddings.embed_media.assert_not_awaited()
    indexing.storage.put.assert_not_awaited()


@pytest.mark.parametrize("error", [RuntimeError("Lost"), asyncio.CancelledError()])
async def should_remove_the_source_when_the_commit_fails(error):
    indexing = Indexing()
    indexing.uow.commit.side_effect = error

    with pytest.raises(type(error)):
        await indexing.service.index_document(CONTENT, **UPLOAD)

    [key, _] = indexing.storage.put.await_args.args
    indexing.storage.delete.assert_awaited_once_with(key)


async def should_reuse_an_indexed_document_without_reembedding():
    indexing = Indexing()
    document = stored_document(**embedding_space(indexing.config))
    indexing.uow.rag.get_document_by_hash.return_value = document

    result = await indexing.service.index_document(
        CONTENT, **{**UPLOAD, "title": "New upload title"}
    )

    assert result.document.id == document.id
    assert result.created is False
    assert result.chunk_count == 26
    assert result.embedding_time_ms == 0
    indexing.embeddings.embed_documents.assert_not_awaited()


async def should_refuse_to_reuse_a_document_that_is_not_indexed():
    indexing = Indexing()
    document = stored_document(status=DocumentStatus.FAILED)
    indexing.uow.rag.get_document_by_hash.return_value = document

    with pytest.raises(DocumentNotIndexedError) as caught:
        await indexing.service.index_document(CONTENT, **UPLOAD)

    assert caught.value.details == {"document_id": str(document.id), "status": "failed"}


@pytest.mark.parametrize(
    "previous",
    [
        {"embedding_model": "previous-model"},
        {"embedding_document_prefix": "passage: "},
        # Indexed before the model was recorded.
        {"embedding_model": None, "embedding_document_prefix": None},
    ],
)
async def should_embed_again_when_the_embedding_settings_changed(previous):
    indexing = Indexing()
    document = stored_document(
        **{**embedding_space(indexing.config), **previous}, chunk_count=1
    )
    key = f"{document.id}/{document.content_hash}/gr20.md"
    document.storage_key = key
    indexing.uow.rag.get_document_by_hash.return_value = document
    indexing.storage.get.side_effect = None
    indexing.storage.get.return_value = CONTENT

    async def embed_documents(texts):
        # The pooled connection is released during the call.
        indexing.uow.rollback.assert_awaited_once()
        return [[1.0] for _ in texts]

    indexing.embeddings.embed_documents.side_effect = embed_documents

    result = await indexing.service.index_document(CONTENT, **UPLOAD)

    assert result.document.id == document.id
    assert result.created is False
    assert was_embedded_with(indexing.config, result.document)
    indexing.uow.rag.replace_chunks.assert_awaited_once()
    indexing.storage.put.assert_not_awaited()


@pytest.mark.parametrize(
    ("stored", "uploaded", "expected"),
    [
        ("old.md", "", "old.md"),
        ("old.md", "new.md", "new.md"),
        ("", "new.md", "new.md"),
        # The oldest sources have no name.
        ("", "", "source.md"),
        ("", "notes", "source.md"),
    ],
)
async def should_name_a_rebuilt_document_after_the_upload_then_the_source(
    stored, uploaded, expected
):
    indexing = Indexing()
    document = stored_document()
    key = f"{document.id}/{document.content_hash}"
    document.storage_key = f"{key}/{stored}" if stored else key
    indexing.uow.rag.get_document_by_hash.return_value = document

    await indexing.service.index_document(
        CONTENT, title="GR20", filename=uploaded, force=True
    )

    indexing.select_extractor.assert_called_once_with("text/markdown", expected)


async def should_reject_oversized_content_before_database_or_embeddings():
    indexing = Indexing(MAX_UPLOAD_BYTES=8)

    with pytest.raises(ValueError, match="maximum upload size"):
        await indexing.service.index_document(b"123456789", **UPLOAD)

    indexing.uow.require_embedding_schema.assert_not_awaited()
    indexing.uow.rag.get_document_by_hash.assert_not_awaited()
    indexing.embeddings.embed_documents.assert_not_awaited()


async def should_reject_too_many_chunks_before_embeddings():
    indexing = Indexing(MAX_CHUNKS_PER_DOC=1)
    indexing.chunker.split.side_effect = DocumentLimitError()

    with pytest.raises(DocumentLimitError):
        await indexing.service.index_document(CONTENT, **UPLOAD)

    indexing.chunker.split.assert_awaited_once_with(TEXT, max_chunks=1)
    indexing.embeddings.embed_documents.assert_not_awaited()
    indexing.uow.rag.create_document.assert_not_awaited()


@pytest.mark.parametrize("field", ["title", "uri"])
async def should_reject_a_text_that_cannot_be_stored_before_embeddings(field):
    indexing = Indexing()

    with pytest.raises(InvalidInputError):
        await indexing.service.index_document(CONTENT, **{**UPLOAD, field: "a\0b"})

    indexing.embeddings.embed_documents.assert_not_awaited()


async def should_reuse_the_document_that_another_upload_stored_meanwhile():
    indexing = Indexing()
    stored = stored_document(**embedding_space(indexing.config))
    indexing.uow.rag.get_document_by_hash.side_effect = [None, stored]
    indexing.uow.rag.create_document.return_value = False

    result = await indexing.service.index_document(CONTENT, **UPLOAD)

    assert (result.document, result.created, result.chunk_count) == (stored, False, 26)
    indexing.uow.rag.add_chunks.assert_not_awaited()
    indexing.uow.commit.assert_not_awaited()
    indexing.storage.put.assert_not_awaited()


async def should_ask_for_a_new_upload_when_the_other_document_is_gone():
    indexing = Indexing()
    indexing.uow.rag.create_document.return_value = False

    with pytest.raises(DocumentNotFoundError, match="send it again"):
        await indexing.service.index_document(CONTENT, **UPLOAD)


async def should_reject_a_document_without_text():
    indexing = Indexing(sections=[])

    with pytest.raises(EmptyDocumentError):
        await indexing.service.index_document(CONTENT, **UPLOAD)

    indexing.embeddings.embed_documents.assert_not_awaited()


async def should_delete_the_document_then_its_source():
    indexing = Indexing()
    document = stored_document()
    key = f"{document.id}/{document.content_hash}/gr20.md"
    document.storage_key = key
    indexing.uow.rag.get_document.return_value = document
    indexing.storage.get.side_effect = None
    indexing.storage.get.return_value = CONTENT

    await indexing.service.delete_document(document.id)

    indexing.uow.rag.delete_document.assert_awaited_once_with(document.id)
    indexing.storage.delete.assert_awaited_once_with(key)
    indexing.uow.commit.assert_awaited_once()
