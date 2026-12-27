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
from app.config.settings import settings
from app.services.rag.document_source import source_key
from app.services.rag.domain_service import DomainService
from app.services.rag.models import (
    Chunk,
    Document,
    DocumentStatus,
    DomainRecord,
    IndexationOutcome,
    ReindexStatus,
)
from app.utils.error import (
    ConfigurationError,
    DocumentChangedError,
    DocumentLimitError,
    DocumentNotFoundError,
    DomainNotEmptyError,
    DomainNotFoundError,
    DuplicateDocumentError,
    SourceAlteredError,
    SourceMissingError,
)
from test.integration.support import (
    indexation_service,
    reindexation_service,
    vector,
)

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


async def upload(service, **options):
    return await service.index_document(
        CONTENT,
        title="Original",
        uri="https://example.test/original",
        mime_type="text/markdown",
        filename="original.md",
        **options,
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

    assert updated.outcome is IndexationOutcome.REBUILT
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
    assert duplicate.outcome is IndexationOutcome.REUSED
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
    service, _, _ = source_service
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
    monkeypatch.setattr(settings.rag, "MAX_UPLOAD_BYTES", 4)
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

    assert {result.outcome for result in results} == {
        IndexationOutcome.CREATED,
        IndexationOutcome.REUSED,
    }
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
        get_document_header = delete_uow.rag.get_document_header

        async def update_and_hold_row_lock(document):
            updated = await update_document(document)
            index_holds_row_lock.set()
            await delete_started.wait()
            return updated

        async def signal_delete_attempt(document_id, *, lock):
            delete_started.set()
            return await get_document_header(document_id, lock=lock)

        monkeypatch.setattr(index_uow.rag, "update_document", update_and_hold_row_lock)
        monkeypatch.setattr(
            delete_uow.rag, "get_document_header", signal_delete_attempt
        )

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


CORRECTED = b"# Source\n\nThis is the corrected document."


def source_files(root):
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


async def replace(service, document_id, content=CORRECTED, **upload):
    return await service.replace_document(
        document_id,
        content,
        **{
            "uri": "corrected.md",
            "mime_type": "text/markdown",
            "filename": "corrected.md",
            **upload,
        },
    )


async def should_replace_the_content_and_the_source_under_the_same_id(
    repository, source_service, tmp_path
):
    service, storage, _ = source_service
    before = (await upload(service)).document

    result = await replace(service, before.id)

    persisted = await stored_document(repository, before.id)
    assert (result.outcome, result.document.id) == (
        IndexationOutcome.REBUILT,
        before.id,
    )
    assert (persisted.title, persisted.uri) == ("Original", "corrected.md")
    assert persisted.content_hash != before.content_hash
    assert [chunk.content for chunk in persisted.chunks] == [CORRECTED.decode()]
    assert list(source_files(tmp_path).values()) == [CORRECTED]
    assert await storage.get(persisted.storage_key) == CORRECTED


@pytest.mark.parametrize("step", ["embed", "put", "commit"])
@pytest.mark.parametrize("error", [RuntimeError("Failed"), asyncio.CancelledError()])
async def should_keep_the_old_document_when_its_replacement_fails(
    repository, source_service, monkeypatch, tmp_path, step, error
):
    service, storage, embeddings = source_service
    document_id = (await upload(service)).document.id
    before = await stored_document(repository, document_id)
    files = source_files(tmp_path)
    failing = AsyncMock(side_effect=error)
    target, name = {
        "embed": (embeddings, "embed_documents"),
        "put": (storage, "put"),
        "commit": (repository.session, "commit"),
    }[step]
    monkeypatch.setattr(target, name, failing)

    with pytest.raises(type(error)):
        await replace(service, document_id)
    await repository.session.rollback()

    failing.assert_awaited_once()
    assert await stored_document(repository, document_id) == before
    assert source_files(tmp_path) == files


async def should_succeed_when_only_the_old_source_cannot_be_deleted(
    repository, source_service, monkeypatch, caplog
):
    service, storage, _ = source_service
    document_id = (await upload(service)).document.id
    monkeypatch.setattr(storage, "delete", AsyncMock(side_effect=OSError("Read-only")))

    await replace(service, document_id)

    persisted = await stored_document(repository, document_id)
    assert await storage.get(persisted.storage_key) == CORRECTED
    assert "was not deleted" in caplog.text


async def should_keep_a_source_that_came_back_before_its_deletion(
    repository, source_service, monkeypatch
):
    service, storage, embeddings = source_service
    original = (await upload(service)).document
    remove = service._remove_replaced_source

    async def restore_then_remove(document_id, key):
        async with async_sessionmaker(
            repository.session.bind, expire_on_commit=False
        )() as session:
            other = indexation_service(
                SqlAlchemyRagUnitOfWork(session), embeddings, storage
            )
            await replace(other, document_id, CONTENT, filename="original.md")
        await remove(document_id, key)

    monkeypatch.setattr(service, "_remove_replaced_source", restore_then_remove)

    await replace(service, original.id)

    persisted = await stored_document(repository, original.id)
    assert persisted.storage_key == original.storage_key
    assert await storage.get(persisted.storage_key) == CONTENT


@pytest.mark.parametrize("seen_by", ["service", "database"])
async def should_refuse_the_content_of_another_document(
    repository, source_service, monkeypatch, tmp_path, seen_by
):
    service, _, _ = source_service
    document_id = (await upload(service)).document.id
    other = await service.index_document(
        CORRECTED, title="Other", mime_type="text/markdown", filename="other.md"
    )
    before = await stored_document(repository, document_id)
    files = source_files(tmp_path)
    if seen_by == "database":
        # The other upload commits after the service looked for the content.
        monkeypatch.setattr(
            RagRepository, "get_document_by_hash", AsyncMock(return_value=None)
        )

    with pytest.raises(DuplicateDocumentError) as caught:
        await replace(service, document_id)
    await repository.session.rollback()

    if seen_by == "service":
        assert caught.value.details == {"document_id": str(other.document.id)}
    assert await stored_document(repository, document_id) == before
    assert source_files(tmp_path) == files


async def should_rebuild_from_the_original_after_a_change_of_chunk_size(
    repository, source_service, monkeypatch, tmp_path
):
    service, storage, embeddings = source_service
    before = (await upload(service)).document
    files = source_files(tmp_path)
    monkeypatch.setattr(settings.rag, "CHUNK_SIZE", 200)
    service = indexation_service(service._uow, embeddings, storage)

    first = await reindexation_service(service).reindex_stale_documents()
    second = await reindexation_service(service).reindex_stale_documents()

    assert [o.status for o in first + second] == [
        ReindexStatus.REINDEXED,
        ReindexStatus.UP_TO_DATE,
    ]
    persisted = await stored_document(repository, before.id)
    assert (persisted.chunk_size, persisted.storage_key) == (200, before.storage_key)
    assert len(persisted.chunks) == persisted.chunk_count == before.chunk_count
    assert source_files(tmp_path) == files


@pytest.mark.parametrize("stored", [None, b"# Edited by hand"])
async def should_keep_the_index_without_the_right_original(
    repository, source_service, stored
):
    service, storage, _ = source_service
    original = (await upload(service)).document
    before = await stored_document(repository, original.id)
    if stored is None:
        await storage.delete(original.storage_key)
    else:
        await storage.put(original.storage_key, stored)

    reindexation = reindexation_service(service)
    with pytest.raises(SourceMissingError if stored is None else SourceAlteredError):
        await reindexation.reindex_document(original.id)
    await repository.session.rollback()

    assert await stored_document(repository, original.id) == before

    # What the message of the error asks for.
    await service.index_document(
        CONTENT, "Original", mime_type="text/markdown", filename="a.md", force=True
    )
    assert await storage.get(original.storage_key) == CONTENT


@pytest.mark.parametrize("stored", [None, b"# Edited by hand"])
async def should_put_the_original_back_when_replaced_by_the_same_content(
    repository, source_service, stored
):
    service, storage, _ = source_service
    original = (await upload(service)).document
    if stored is None:
        await storage.delete(original.storage_key)
    else:
        await storage.put(original.storage_key, stored)

    result = await replace(service, original.id, CONTENT, title="Renamed")

    assert result.outcome is IndexationOutcome.REUSED
    assert await storage.get(original.storage_key) == CONTENT
    assert (await stored_document(repository, original.id)).title == "Renamed"


async def should_report_each_document_when_reindexing_all(repository, source_service):
    service, storage, _ = source_service
    documents = {}
    for name in ("unreadable", "current", "stale", "no_key", "missing", "altered"):
        result = await service.index_document(
            f"# {name}\n\nBody.".encode(),
            title=name,
            mime_type="text/markdown",
            filename=f"{name}.md",
        )
        document = result.document
        if name != "current":
            document = await repository.update_document(
                document.model_copy(
                    update={
                        "chunk_size": None,
                        "storage_key": None
                        if name == "no_key"
                        else document.storage_key,
                    }
                )
            )
            await repository.session.commit()
        documents[document.id] = name
        if name == "missing":
            await storage.delete(document.storage_key)
        if name == "altered":
            await storage.put(document.storage_key, b"# Edited by hand")
        if name == "unreadable":
            # A folder in place of the file fails to open, whoever runs the tests.
            await storage.delete(document.storage_key)
            (storage.base_path / document.storage_key).mkdir()

    outcomes = await reindexation_service(service).reindex_stale_documents()

    assert {documents[o.document_id]: (o.status, o.error_code) for o in outcomes} == {
        "current": (ReindexStatus.UP_TO_DATE, None),
        "stale": (ReindexStatus.REINDEXED, None),
        "no_key": (ReindexStatus.FAILED, "SOURCE_MISSING"),
        "missing": (ReindexStatus.FAILED, "SOURCE_MISSING"),
        "altered": (ReindexStatus.FAILED, "SOURCE_ALTERED"),
        "unreadable": (ReindexStatus.FAILED, "SOURCE_UNREADABLE"),
    }
    for document_id in documents:
        assert len((await stored_document(repository, document_id)).chunks) == 1


@pytest.fixture
async def two_services(repository, source_service):
    """Two requests that both finish embedding before either of them writes."""
    _, storage, _ = source_service
    embedding = asyncio.Barrier(2)

    async def embed_documents(texts):
        await embedding.wait()
        return [vector(1, 0) for _ in texts]

    embeddings = AsyncMock()
    embeddings.embed_documents.side_effect = embed_documents
    sessions = async_sessionmaker(repository.session.bind, expire_on_commit=False)
    async with sessions() as first, sessions() as second:
        yield [
            indexation_service(SqlAlchemyRagUnitOfWork(session), embeddings, storage)
            for session in (first, second)
        ]


async def should_store_the_chunks_once_after_two_concurrent_rebuilds(
    repository, source_service, two_services
):
    original = (await upload(source_service[0])).document

    async with asyncio.timeout(30):
        await asyncio.gather(
            *(
                reindexation_service(service).reindex_document(original.id)
                for service in two_services
            )
        )

    persisted = await stored_document(repository, original.id)
    assert len(persisted.chunks) == persisted.chunk_count == original.chunk_count


async def should_not_overwrite_a_replacement_with_a_concurrent_rebuild(
    repository, source_service, two_services, monkeypatch, tmp_path
):
    original = (await upload(source_service[0])).document
    rebuilding, replacing = two_services
    replaced = asyncio.Event()
    lock_unchanged = rebuilding._lock_unchanged

    async def lock_after_the_replacement(document):
        await replaced.wait()
        return await lock_unchanged(document)

    monkeypatch.setattr(rebuilding, "_lock_unchanged", lock_after_the_replacement)

    async def correct():
        await replace(replacing, original.id)
        replaced.set()

    async with asyncio.timeout(30):
        rebuild, _ = await asyncio.gather(
            reindexation_service(rebuilding).reindex_document(original.id),
            correct(),
            return_exceptions=True,
        )

    assert isinstance(rebuild, DocumentChangedError)
    persisted = await stored_document(repository, original.id)
    assert [chunk.content for chunk in persisted.chunks] == [CORRECTED.decode()]
    assert list(source_files(tmp_path).values()) == [CORRECTED]


async def should_not_bring_back_a_document_deleted_during_its_rebuild(
    repository, source_service, tmp_path
):
    service, storage, embeddings = source_service
    original = (await upload(service)).document

    async def delete_meanwhile(texts):
        async with async_sessionmaker(repository.session.bind)() as session:
            other = indexation_service(
                SqlAlchemyRagUnitOfWork(session), embeddings, storage
            )
            await other.delete_document(original.id)
        return [vector(1, 0) for _ in texts]

    embeddings.embed_documents.side_effect = delete_meanwhile
    reindexation = reindexation_service(service)

    with pytest.raises(DocumentNotFoundError):
        await reindexation.reindex_document(original.id)

    assert source_files(tmp_path) == {}


@pytest.fixture
async def other_request(repository):
    """An empty domain, and the service of another request that can delete it."""
    await repository.create_domain(DomainRecord(name="gr20"))
    await repository.session.commit()
    sessions = async_sessionmaker(repository.session.bind, expire_on_commit=False)
    async with sessions() as session:
        yield DomainService(SqlAlchemyRagUnitOfWork(session))


async def should_refuse_an_upload_whose_domain_is_deleted_while_embedding(
    repository, source_service, other_request, tmp_path
):
    service, _, embeddings = source_service

    async def embed_documents(texts):
        await other_request.delete_domain("gr20")
        return [vector(1, 0) for _ in texts]

    embeddings.embed_documents.side_effect = embed_documents

    async with asyncio.timeout(30):
        with pytest.raises(DomainNotFoundError):
            await upload(service, domain="gr20")

    await repository.session.rollback()
    assert await repository.list_documents() == ([], 0)
    assert source_files(tmp_path) == {}


async def should_not_delete_a_domain_that_an_upload_is_joining(
    repository, source_service, other_request, monkeypatch
):
    service, _, _ = source_service
    create_document = RagRepository.create_document
    deletions = []

    async def create_while_the_domain_is_deleted(self, document):
        created = await create_document(self, document)
        deletions.append(asyncio.create_task(other_request.delete_domain("gr20")))
        finished, _ = await asyncio.wait(deletions, timeout=0.5)
        assert not finished, "The deletion must wait for the upload"
        return created

    monkeypatch.setattr(
        RagRepository, "create_document", create_while_the_domain_is_deleted
    )

    async with asyncio.timeout(30):
        result = await upload(service, domain="gr20")
        with pytest.raises(DomainNotEmptyError):
            await deletions[0]

    stored = await stored_document(repository, result.document.id)
    assert stored.domain == "gr20"
