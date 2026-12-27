"""Regression coverage for repeated uploads of the same document."""

import asyncio
import hashlib

import pytest

from app.services.rag.embedding_space import is_stale
from app.services.rag.models import (
    DocumentStatus,
    IndexationOutcome,
    MediaType,
)
from app.utils.error import (
    DocumentLimitError,
    DocumentNotFoundError,
    DocumentNotIndexedError,
    DomainNotFoundError,
    EmptyDocumentError,
    InvalidInputError,
    UnsupportedDocumentError,
)
from test.unit.services.rag.indexing import (
    CONTENT,
    TEXT,
    UPLOAD,
    Indexing,
    stored_document,
    with_source,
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
    assert result.outcome is IndexationOutcome.CREATED
    assert (document.status, document.uri) == (DocumentStatus.INDEXED, "file://gr20.md")
    assert not is_stale(indexing.config, document)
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
    document = stored_document(**indexing.up_to_date())
    indexing.uow.rag.get_document_by_hash.return_value = document

    result = await indexing.service.index_document(
        CONTENT, **{**UPLOAD, "title": "New upload title"}
    )

    assert result.document.id == document.id
    assert result.outcome is IndexationOutcome.REUSED
    assert result.chunk_count == 26
    assert result.embedding_time_ms == 0
    indexing.embeddings.embed_documents.assert_not_awaited()


async def should_record_the_domain_of_a_new_document():
    indexing = Indexing()

    result = await indexing.service.index_document(CONTENT, **UPLOAD, domain="gr20")

    assert result.document.domain == "gr20"
    [document] = indexing.uow.rag.create_document.await_args.args
    assert document.domain == "gr20"


async def should_refuse_an_unknown_domain_before_any_work():
    indexing = Indexing()
    indexing.uow.rag.require_domain.side_effect = DomainNotFoundError()

    with pytest.raises(DomainNotFoundError):
        await indexing.service.index_document(CONTENT, **UPLOAD, domain="gr2o")

    indexing.embeddings.embed_documents.assert_not_awaited()


async def should_move_a_known_document_without_embedding_it_again():
    indexing = Indexing()
    document = stored_document(**indexing.up_to_date())
    moved = document.model_copy(update={"domain": "gr20"})
    indexing.uow.rag.get_document_by_hash.return_value = document
    indexing.uow.rag.move_document.return_value = moved

    result = await indexing.service.index_document(CONTENT, **UPLOAD, domain="gr20")

    assert (result.document, result.chunk_count) == (moved, 26)
    assert result.outcome is IndexationOutcome.REUSED
    indexing.uow.rag.move_document.assert_awaited_once_with(document.id, "gr20")
    indexing.uow.commit.assert_awaited_once()
    indexing.embeddings.embed_documents.assert_not_awaited()
    indexing.storage.put.assert_not_awaited()


@pytest.mark.parametrize("domain", ["gr20", None])
async def should_leave_a_document_in_its_domain(domain):
    indexing = Indexing()
    document = stored_document(domain="gr20", **indexing.up_to_date())
    indexing.uow.rag.get_document_by_hash.return_value = document

    result = await indexing.service.index_document(CONTENT, **UPLOAD, domain=domain)

    assert result.document == document
    indexing.uow.rag.move_document.assert_not_awaited()
    indexing.uow.commit.assert_not_awaited()


@pytest.mark.parametrize(("domain", "expected"), [(None, "gr20"), ("hiking", "hiking")])
async def should_keep_the_domain_of_a_rebuilt_document_unless_another_is_named(
    domain, expected
):
    indexing = Indexing()
    indexing.store(with_source(stored_document(domain="gr20")))

    await indexing.service.index_document(CONTENT, **UPLOAD, force=True, domain=domain)

    [updated] = indexing.uow.rag.update_document.await_args.args
    assert updated.domain == expected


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
        {"chunk_size": 299},
        {"chunk_overlap": 49},
        {"chunker_version": 0},
        # Indexed before the chunking was recorded.
        {"chunk_size": None, "chunk_overlap": None, "chunker_version": None},
    ],
)
async def should_index_again_when_the_settings_changed(previous):
    indexing = Indexing()
    document = stored_document(**{**indexing.up_to_date(), **previous}, chunk_count=1)
    key = f"{document.id}/{document.content_hash}/gr20.md"
    document.storage_key = key
    indexing.store(document)

    async def embed_documents(texts):
        # The pooled connection is released during the call.
        indexing.uow.rollback.assert_awaited_once()
        return [[1.0] for _ in texts]

    indexing.embeddings.embed_documents.side_effect = embed_documents

    result = await indexing.service.index_document(CONTENT, **UPLOAD)

    assert result.document.id == document.id
    assert result.outcome is IndexationOutcome.REBUILT
    assert not is_stale(indexing.config, result.document)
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
    indexing.store(document)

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
    stored = stored_document(**indexing.up_to_date())
    indexing.uow.rag.get_document_by_hash.side_effect = [None, stored]
    indexing.uow.rag.create_document.return_value = False

    result = await indexing.service.index_document(CONTENT, **UPLOAD)

    assert (result.document, result.chunk_count) == (stored, 26)
    assert result.outcome is IndexationOutcome.REUSED
    indexing.uow.rag.add_chunks.assert_not_awaited()
    indexing.uow.commit.assert_not_awaited()
    indexing.storage.put.assert_not_awaited()


async def should_move_the_document_that_another_upload_stored_meanwhile():
    indexing = Indexing()
    stored = stored_document(domain="other", **indexing.up_to_date())
    indexing.uow.rag.get_document_by_hash.side_effect = [None, stored]
    indexing.uow.rag.create_document.return_value = False
    indexing.uow.rag.move_document.return_value = stored

    await indexing.service.index_document(CONTENT, **UPLOAD, domain="gr20")

    indexing.uow.rag.move_document.assert_awaited_once_with(stored.id, "gr20")
    indexing.uow.commit.assert_awaited_once()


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
    indexing.store(document)

    await indexing.service.delete_document(document.id)

    indexing.uow.rag.get_document_header.assert_awaited_once_with(
        document.id, lock=True
    )
    indexing.uow.rag.delete_document.assert_awaited_once_with(document.id)
    indexing.storage.delete.assert_awaited_once_with(key)
    indexing.uow.commit.assert_awaited_once()


def should_never_find_a_media_file_stale_because_of_the_chunking():
    indexing = Indexing(CHUNK_SIZE=100)
    image = with_source(
        stored_document(**Indexing().up_to_date(is_media=True)), "camp.png"
    )

    assert not is_stale(indexing.config, image)


async def should_give_a_document_without_source_key_the_uploaded_original():
    indexing = Indexing()
    document = stored_document()
    indexing.store(document, content=None)

    result = await indexing.service.index_document(CONTENT, **UPLOAD, force=True)

    key = f"{document.id}/{document.content_hash}/gr20.md"
    assert result.document.storage_key == key
    indexing.storage.put.assert_awaited_once_with(key, CONTENT)


async def should_replace_by_the_same_content_without_embedding():
    indexing = Indexing()
    indexing.store(with_source(stored_document(**indexing.up_to_date())))

    result = await indexing.service.replace_document(
        indexing.uow.rag.get_document_header.return_value.id,
        CONTENT,
        filename="gr20.md",
        title="Renamed",
    )

    assert result.document.title == "Renamed"
    assert result.outcome is IndexationOutcome.REUSED
    indexing.embeddings.embed_documents.assert_not_awaited()
    indexing.uow.rag.replace_chunks.assert_not_awaited()
    indexing.uow.commit.assert_awaited_once()


@pytest.mark.parametrize("title", ["", "Renamed"])
@pytest.mark.parametrize("stored", [None, b"# Edited"])
async def should_put_the_original_back_when_the_same_content_is_sent(stored, title):
    indexing = Indexing()
    document = with_source(stored_document(**indexing.up_to_date()))
    indexing.store(document, stored)

    async def commit():
        # The source is in place, and can still be restored if this fails.
        indexing.storage.put.assert_awaited_once_with(document.storage_key, CONTENT)

    indexing.uow.commit.side_effect = commit

    result = await indexing.service.replace_document(
        document.id, CONTENT, filename="gr20.md", title=title
    )

    assert result.document.title == (title or "GR20")
    assert result.outcome is IndexationOutcome.REUSED
    indexing.uow.rag.get_document_header.assert_awaited_with(document.id, lock=True)
    indexing.uow.commit.assert_awaited_once()
    indexing.embeddings.embed_documents.assert_not_awaited()


async def should_not_rewrite_an_intact_original_when_the_same_content_is_sent():
    indexing = Indexing()
    document = with_source(stored_document(**indexing.up_to_date()))
    indexing.store(document)

    await indexing.service.replace_document(document.id, CONTENT, filename="gr20.md")

    indexing.storage.get.assert_awaited_once_with(
        document.storage_key, max_bytes=indexing.config.MAX_UPLOAD_BYTES
    )
    indexing.storage.put.assert_not_awaited()
    indexing.storage.delete.assert_not_awaited()


async def should_undo_the_repair_of_the_original_when_the_commit_fails():
    indexing = Indexing()
    document = with_source(stored_document(**indexing.up_to_date()))
    indexing.store(document, content=None)
    indexing.uow.commit.side_effect = RuntimeError("Lost")

    with pytest.raises(RuntimeError, match="Lost"):
        await indexing.service.replace_document(
            document.id, CONTENT, filename="gr20.md"
        )

    indexing.storage.delete.assert_awaited_once_with(document.storage_key)


async def should_store_the_original_of_a_document_without_source_key():
    indexing = Indexing()
    document = stored_document(**indexing.up_to_date())
    indexing.store(document, content=None)

    result = await indexing.service.replace_document(
        document.id, CONTENT, filename="gr20.md"
    )

    key = f"{document.id}/{document.content_hash}/gr20.md"
    assert result.document.storage_key == key
    indexing.storage.put.assert_awaited_once_with(key, CONTENT)


async def should_rewrite_the_chunk_of_a_renamed_image():
    indexing = Indexing()
    image = b"\x89PNG\r\n\x1a\npixels"
    document = with_source(
        stored_document(
            content_hash=hashlib.sha256(image).hexdigest(),
            **indexing.up_to_date(is_media=True),
        ),
        "camp.png",
    )
    indexing.store(document, image)

    await indexing.service.replace_document(
        document.id, image, title="Renamed", filename="camp.png"
    )

    _, [chunk] = indexing.uow.rag.replace_chunks.await_args.args
    assert chunk.content == "Renamed"
