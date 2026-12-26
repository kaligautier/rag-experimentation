"""Service transactions verified against PostgreSQL and real source files."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.adapters.persistence.entities import RagChunkEntity, RagDocumentEntity
from app.adapters.persistence.rag_repository import RagRepository
from app.adapters.persistence.unit_of_work import SqlAlchemyRagUnitOfWork
from app.adapters.storage.object_storage import LocalFileStorageAdapter
from app.services.rag.document_source import source_key
from app.services.rag.models import Chunk, Document, DocumentStatus
from app.utils.error import (
    ConfigurationError,
    DocumentLimitError,
    DocumentNotFoundError,
)
from test.integration.support import indexation_service, vector

CONTENT = b"# Source\n\nKeep this original document."


@pytest.fixture
def source_service(repository, tmp_path):
    storage = LocalFileStorageAdapter(str(tmp_path))
    embeddings = AsyncMock()
    embeddings.embed_documents.side_effect = lambda texts: [vector(1, 0) for _ in texts]
    uow = SqlAlchemyRagUnitOfWork(repository.session)
    service = indexation_service(uow, embeddings, storage)
    return service, storage, embeddings


async def stored_document(repository, document_id):
    """Read committed state with an independent session."""
    async with async_sessionmaker(
        repository.session.bind, expire_on_commit=False
    )() as session:
        return await RagRepository(session).get_document(document_id)


async def upload(service):
    return await service.index_document(
        CONTENT,
        title="Original",
        uri="https://example.test/original",
        mime_type="text/markdown",
        filename="original.md",
    )


@pytest.mark.parametrize("filename", ["renamed.md", ""])
async def should_reindex_in_place_and_preserve_source_identity(
    repository, source_service, tmp_path, filename
):
    service, storage, _ = source_service
    original = await upload(service)
    before = await stored_document(repository, original.document.id)
    original_files = {path for path in tmp_path.rglob("*") if path.is_file()}

    updated = await service.index_document(
        CONTENT,
        title="Updated",
        uri="https://example.test/replacement",
        mime_type="text/plain",
        filename=filename,
        force=True,
    )
    persisted = await stored_document(repository, original.document.id)

    assert updated.created is False
    assert persisted.uri == before.uri
    assert persisted.mime_type == before.mime_type
    assert updated.document.uri == before.uri
    assert updated.document.mime_type == before.mime_type
    assert persisted.created_at == before.created_at
    assert persisted.updated_at == updated.document.updated_at
    assert persisted.title == "Updated"
    assert persisted.storage_key == before.storage_key
    assert await storage.get(persisted.storage_key) == CONTENT
    assert {path for path in tmp_path.rglob("*") if path.is_file()} == original_files
    assert {chunk.id for chunk in persisted.chunks}.isdisjoint(
        chunk.id for chunk in before.chunks
    )


async def should_reuse_duplicate_upload_without_new_source_or_embeddings(
    repository, source_service, tmp_path
):
    service, storage, embeddings = source_service
    original = await upload(service)
    files = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    embeddings.embed_documents.reset_mock()

    duplicate = await service.index_document(
        CONTENT, title="Duplicate", mime_type="text/markdown", filename="duplicate.md"
    )

    assert duplicate.document.id == original.document.id
    assert duplicate.created is False
    embeddings.embed_documents.assert_not_awaited()
    assert {
        path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()
    } == files
    assert await storage.get(duplicate.document.storage_key) == CONTENT


async def should_rollback_database_when_source_publication_fails(
    repository, source_service, monkeypatch, tmp_path
):
    service, storage, _ = source_service
    monkeypatch.setattr(
        storage, "put", AsyncMock(side_effect=OSError("Disk unavailable"))
    )
    with pytest.raises(OSError, match="Disk unavailable"):
        await service.index_document(
            CONTENT, title="Failed", mime_type="text/markdown", filename="failed.md"
        )
    await repository.session.rollback()

    async with async_sessionmaker(repository.session.bind)() as session:
        assert (
            await session.scalar(select(func.count()).select_from(RagDocumentEntity))
            == 0
        )
        assert (
            await session.scalar(select(func.count()).select_from(RagChunkEntity)) == 0
        )
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]


@pytest.mark.parametrize(
    "error", [RuntimeError("Commit failed"), asyncio.CancelledError()]
)
async def should_remove_new_source_when_index_commit_fails_or_is_cancelled(
    repository, source_service, monkeypatch, tmp_path, error
):
    service, _, _ = source_service
    monkeypatch.setattr(repository.session, "commit", AsyncMock(side_effect=error))
    with pytest.raises(type(error)):
        await service.index_document(
            CONTENT, title="Original", mime_type="text/markdown", filename="original.md"
        )
    await repository.session.rollback()

    async with async_sessionmaker(repository.session.bind)() as session:
        assert (
            await session.scalar(select(func.count()).select_from(RagDocumentEntity))
            == 0
        )
        assert (
            await session.scalar(select(func.count()).select_from(RagChunkEntity)) == 0
        )
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]


async def should_preserve_source_and_chunks_when_forced_index_commit_fails(
    repository, source_service, monkeypatch, tmp_path
):
    service, storage, _ = source_service
    original = await upload(service)
    before = await stored_document(repository, original.document.id)
    files = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    monkeypatch.setattr(
        repository.session,
        "commit",
        AsyncMock(side_effect=RuntimeError("Commit failed")),
    )

    with pytest.raises(RuntimeError, match="Commit failed"):
        await service.index_document(
            CONTENT,
            title="Updated",
            mime_type="text/markdown",
            filename="renamed.md",
            force=True,
        )
    await repository.session.rollback()

    persisted = await stored_document(repository, original.document.id)
    assert persisted.title == before.title
    assert {chunk.id for chunk in persisted.chunks} == {
        chunk.id for chunk in before.chunks
    }
    assert {
        path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()
    } == files


async def should_delete_committed_document_chunks_and_original(
    repository, source_service, tmp_path
):
    service, _, _ = source_service
    original = await upload(service)

    await service.delete_document(original.document.id)

    with pytest.raises(DocumentNotFoundError):
        await stored_document(repository, original.document.id)
    async with async_sessionmaker(repository.session.bind)() as session:
        assert (
            await session.scalar(select(func.count()).select_from(RagChunkEntity)) == 0
        )
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]


@pytest.mark.parametrize(
    "error", [RuntimeError("Commit failed"), asyncio.CancelledError()]
)
async def should_restore_source_when_delete_commit_fails_or_is_cancelled(
    repository, source_service, monkeypatch, error
):
    service, storage, _ = source_service
    original = await upload(service)
    key = original.document.storage_key

    async def commit():
        with pytest.raises(FileNotFoundError):
            await storage.get(key)
        raise error

    monkeypatch.setattr(repository.session, "commit", commit)

    with pytest.raises(type(error)):
        await service.delete_document(original.document.id)
    await repository.session.rollback()

    assert await storage.get(key) == CONTENT
    persisted = await stored_document(repository, original.document.id)
    assert persisted.chunk_count > 0
    assert persisted.chunks


async def should_delete_database_rows_when_original_is_already_missing(
    repository, source_service
):
    service, storage, _ = source_service
    original = await upload(service)
    await storage.delete(original.document.storage_key)

    await service.delete_document(original.document.id)
    with pytest.raises(DocumentNotFoundError):
        await stored_document(repository, original.document.id)


async def should_refuse_delete_when_source_backup_exceeds_the_limit(
    repository, source_service, monkeypatch
):
    service, storage, embeddings = source_service
    original = await upload(service)
    key = original.document.storage_key
    monkeypatch.setenv("RAG_MAX_UPLOAD_BYTES", "4")
    uow = SqlAlchemyRagUnitOfWork(repository.session)
    service = indexation_service(uow, embeddings, storage)

    with pytest.raises(DocumentLimitError):
        await service.delete_document(original.document.id)
    await repository.session.rollback()
    assert await storage.get(key) == CONTENT
    assert (await stored_document(repository, original.document.id)).chunks


@pytest.mark.parametrize(
    ("legacy_filename", "new_filename"),
    [("", "renamed.md"), ("", ""), ("legacy.md", ""), ("legacy.md", "renamed.md")],
)
async def should_reuse_legacy_source_paths_across_filename_transitions(
    repository, source_service, tmp_path, legacy_filename, new_filename
):
    import hashlib

    service, storage, _ = source_service
    document = Document(
        title="Legacy",
        uri="",
        mime_type="text/markdown",
        content_hash=hashlib.sha256(CONTENT).hexdigest(),
        status=DocumentStatus.INDEXED,
        chunk_count=1,
    )
    key = source_key(document.id, document.content_hash, legacy_filename)
    document.storage_key = key
    await repository.create_document(document)
    await repository.add_chunks(
        document.id,
        [
            Chunk(
                document_id=document.id,
                content=CONTENT.decode(),
                embedding=vector(1, 0),
                chunk_index=0,
            )
        ],
    )
    await storage.put(key, CONTENT)
    await repository.session.commit()
    files = {path for path in tmp_path.rglob("*") if path.is_file()}

    result = await service.index_document(
        CONTENT,
        title="Reindexed",
        mime_type="text/plain",
        filename=new_filename,
        force=True,
    )

    assert result.document.uri == ""
    assert result.document.mime_type == "text/markdown"
    assert result.document.storage_key == key
    assert await storage.get(key) == CONTENT
    assert {path for path in tmp_path.rglob("*") if path.is_file()} == files
    assert (await stored_document(repository, document.id)).storage_key == key


async def should_restore_deleted_source_before_cancellation_finishes(
    repository, source_service, monkeypatch
):
    service, storage, _ = source_service
    original = await upload(service)
    key = original.document.storage_key
    deleting = asyncio.Event()

    async def wait_forever():
        deleting.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(repository.session, "commit", wait_forever)
    task = asyncio.create_task(service.delete_document(original.document.id))
    await deleting.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await repository.session.rollback()

    assert await storage.get(key) == CONTENT
    assert (await stored_document(repository, original.document.id)).chunks


async def should_refuse_a_document_without_source_key_without_reading_uri(
    repository, source_service, tmp_path
):
    service, storage, _ = source_service
    original = await upload(service)
    document = await repository.get_document(original.document.id)
    key = document.storage_key
    await repository.update_document(document.model_copy(update={"storage_key": None}))
    await repository.session.commit()

    with pytest.raises(ConfigurationError, match="source"):
        await service.delete_document(document.id)
    await repository.session.rollback()
    assert await storage.get(key) == CONTENT
    assert (
        await stored_document(repository, document.id)
    ).uri == "https://example.test/original"


async def upload_twice_at_once(repository, storage, *, force):
    """Two requests that have both finished their reads before either one writes."""
    both_embedding = asyncio.Barrier(2)

    async def embed_documents(texts):
        await both_embedding.wait()
        return [vector(1, 0) for _ in texts]

    embeddings = AsyncMock()
    embeddings.embed_documents.side_effect = embed_documents
    sessions = async_sessionmaker(repository.session.bind, expire_on_commit=False)

    async def send():
        async with sessions() as session:
            uow = SqlAlchemyRagUnitOfWork(session)
            return await indexation_service(uow, embeddings, storage).index_document(
                CONTENT,
                title="Original",
                mime_type="text/markdown",
                filename="original.md",
                force=force,
            )

    async with asyncio.timeout(30):
        return await asyncio.gather(send(), send())


async def should_store_one_document_for_two_simultaneous_first_uploads(
    repository, source_service, tmp_path
):
    _, storage, _ = source_service

    results = await upload_twice_at_once(repository, storage, force=False)

    assert sorted(result.created for result in results) == [False, True]
    [document_id] = {result.document.id for result in results}
    document = await stored_document(repository, document_id)
    assert len(document.chunks) == document.chunk_count
    assert await storage.get(document.storage_key) == CONTENT
    assert len([path for path in tmp_path.rglob("*") if path.is_file()]) == 1


async def should_not_duplicate_the_chunks_on_simultaneous_forced_uploads(
    repository, source_service
):
    service, storage, _ = source_service
    original = await upload(service)

    await upload_twice_at_once(repository, storage, force=True)

    document = await stored_document(repository, original.document.id)
    assert len(document.chunks) == document.chunk_count == original.chunk_count


async def should_serialize_source_deletion_with_concurrent_forced_reindex(
    repository, source_service, monkeypatch, tmp_path
):
    service, storage, embeddings = source_service
    original = await upload(service)
    key = original.document.storage_key
    index_holds_row_lock = asyncio.Event()
    delete_started = asyncio.Event()
    sessions = async_sessionmaker(repository.session.bind, expire_on_commit=False)

    async with sessions() as index_session, sessions() as delete_session:
        index_uow = SqlAlchemyRagUnitOfWork(index_session)
        delete_uow = SqlAlchemyRagUnitOfWork(delete_session)
        index_service = indexation_service(index_uow, embeddings, storage)
        delete_service = indexation_service(delete_uow, embeddings, storage)
        update_document = index_uow.rag.update_document
        delete_document = delete_uow.rag.delete_document

        async def update_and_hold_row_lock(document):
            updated = await update_document(document)
            index_holds_row_lock.set()
            await delete_started.wait()
            return updated

        async def signal_delete_attempt(document_id):
            delete_started.set()
            await delete_document(document_id)

        monkeypatch.setattr(index_uow.rag, "update_document", update_and_hold_row_lock)
        monkeypatch.setattr(delete_uow.rag, "delete_document", signal_delete_attempt)

        async def delete():
            await index_holds_row_lock.wait()
            await delete_service.delete_document(original.document.id)

        async with asyncio.timeout(30):
            await asyncio.gather(
                index_service.index_document(
                    CONTENT,
                    title="Concurrent reindex",
                    mime_type="text/markdown",
                    filename="renamed.md",
                    force=True,
                ),
                delete(),
            )

    with pytest.raises(DocumentNotFoundError):
        await stored_document(repository, original.document.id)
    with pytest.raises(FileNotFoundError):
        await storage.get(key)
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]
