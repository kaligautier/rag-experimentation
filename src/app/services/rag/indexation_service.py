"""Document indexation service for RAG."""

import hashlib
import logging
import time
from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager, suppress
from uuid import UUID

from app.config.settings import RagSettings
from app.ports.rag import (
    EmbeddingsServicePort,
    ExtractorSelector,
    ObjectStoragePort,
    RagUnitOfWork,
    TextChunkerPort,
)
from app.services.rag.document_source import (
    MAX_TITLE_LENGTH,
    MAX_URI_LENGTH,
    changing_source,
    is_markdown,
    source_filename,
    source_key,
    stored_source_key,
    validate_filename,
    validate_text,
)
from app.services.rag.embedding_space import (
    index_settings,
    is_media_document,
    is_stale,
)
from app.services.rag.media import MediaFormat, get_media_format
from app.services.rag.models import (
    Chunk,
    Document,
    DocumentStatus,
    IndexationOutcome,
    IndexationResult,
    ParsedChunk,
    ReindexOutcome,
    ReindexStatus,
)
from app.utils.error import (
    AppError,
    ConfigurationError,
    DocumentChangedError,
    DocumentLimitError,
    DocumentNotFoundError,
    DocumentNotIndexedError,
    DuplicateDocumentError,
    EmbeddingError,
    EmbeddingTimeoutError,
    EmbeddingUnavailableError,
    EmptyDocumentError,
    SourceAlteredError,
    SourceMissingError,
    SourceUnreadableError,
)

logger = logging.getLogger(__name__)


class IndexationService:
    """Service for indexing documents (extract → chunk → embed → persist)."""

    def __init__(
        self,
        uow: RagUnitOfWork,
        embeddings: EmbeddingsServicePort,
        storage: ObjectStoragePort,
        select_extractor: ExtractorSelector,
        chunker: TextChunkerPort,
        config: RagSettings,
    ):
        self._uow = uow
        self._embeddings = embeddings
        self._storage = storage
        self._select_extractor = select_extractor
        self._chunker = chunker
        self._config = config

    async def index_document(
        self,
        content: bytes,
        title: str,
        uri: str = "",
        mime_type: str = "application/octet-stream",
        filename: str = "",
        force: bool = False,
        domain: str | None = None,
    ) -> IndexationResult:
        """Index a document and commit it together with its source file.

        Identical content is reused, unless its index is stale: its chunks are then
        rebuilt, as with force. Other content is another document, even under the same
        name: ``replace_document`` corrects an existing one.

        The unit of work must have no pending changes: its read-only transaction ends
        before the embedding calls, so that they do not hold a pooled connection.

        Args:
            content: Document content
            title: Document title
            uri: Original URI/path
            mime_type: MIME type
            filename: Original filename
            force: Rebuild chunks and embeddings for an existing content hash
            domain: Subject of the document; an existing one keeps its own without it

        Returns:
            IndexationResult with its outcome and chunk count

        Raises:
            DomainNotFoundError: The domain does not exist.
        """
        content_hash = await self._check_upload(content, title, uri, filename)
        if domain is not None:
            await self._uow.rag.require_domain(domain)
        logger.info("Indexing document: %s (hash: %s)", title, content_hash)
        existing = await self._uow.rag.get_document_by_hash(content_hash)
        if existing is None:
            document = Document(
                title=title,
                uri=uri or f"file://{filename}",
                mime_type=mime_type,
                content_hash=content_hash,
                domain=domain,
            )
            document.storage_key = source_key(document.id, content_hash, filename)
            return await self._build(document, content, filename)
        if not force:
            _require_indexed(existing)
            if not is_stale(self._config, existing):
                return await self._reuse(existing, domain)
            logger.info("Index settings changed; indexing %s again", existing.id)
        return await self._rebuild(existing, content, title, filename, domain)

    async def replace_document(
        self,
        document_id: UUID,
        content: bytes,
        title: str = "",
        uri: str = "",
        mime_type: str = "application/octet-stream",
        filename: str = "",
    ) -> IndexationResult:
        """Give a document new content under the same ID, and drop its old source.

        Until the commit, the old document, its chunks and its source stay as they are.
        The title stays when none is given, and the domain always does.

        Raises:
            DocumentNotFoundError: No document has this ID.
            DuplicateDocumentError: Another document holds this content.
        """
        content_hash = await self._check_upload(content, title, uri, filename)
        current = await self._uow.rag.get_document_header(document_id)
        title = title or current.title
        if content_hash == current.content_hash:
            return await self._refresh(current, content, title, filename)
        other = await self._uow.rag.get_document_by_hash(content_hash)
        if other is not None:
            raise DuplicateDocumentError(details={"document_id": str(other.id)})

        old_key = stored_source_key(current) if current.storage_key else None
        document = current.model_copy(
            update={
                "title": title,
                "uri": uri or f"file://{filename}",
                "mime_type": mime_type,
                "content_hash": content_hash,
                "storage_key": source_key(document_id, content_hash, filename),
            }
        )
        logger.info("Replacing document %s (hash: %s)", document_id, content_hash)
        result = await self._build(document, content, filename, previous=current)
        if old_key is not None:
            await self._remove_replaced_source(document_id, old_key)
        return result

    async def reindex_document(self, document_id: UUID) -> IndexationResult:
        """Rebuild the chunks and vectors of a document from its stored original.

        Raises:
            DocumentNotFoundError: No document has this ID.
            SourceMissingError: Its original is not stored.
            SourceAlteredError: The stored file is not the one that was indexed.
            SourceUnreadableError: The stored file cannot be read.
            DocumentLimitError: The stored file exceeds the upload limit.
        """
        await self._uow.require_embedding_schema()
        document = await self._uow.rag.get_document_header(document_id)
        return await self._reindex(document)

    async def reindex_stale_documents(self) -> list[ReindexOutcome]:
        """Rebuild the stale documents one by one, each in its own transaction.

        A document that fails keeps its index and does not stop the others. An
        unavailable embedding service does, or one that fails even for a short text:
        every document would fail. Those already done stay done, and the next call
        skips them.
        """
        await self._uow.require_embedding_schema()
        outcomes = []
        for document_id in await self._uow.rag.list_document_ids():
            outcome = ReindexOutcome(
                document_id=document_id, status=ReindexStatus.UP_TO_DATE
            )
            try:
                document = await self._uow.rag.get_document_header(document_id)
                if is_stale(self._config, document):
                    await self._reindex(document)
                    outcome.status = ReindexStatus.REINDEXED
            except EmbeddingUnavailableError:
                raise
            except AppError as error:
                if isinstance(
                    error, (EmbeddingError, EmbeddingTimeoutError, ConfigurationError)
                ):
                    await self._require_embedding_service()
                logger.warning("Document %s was not reindexed: %s", document_id, error)
                outcome.status = ReindexStatus.FAILED
                outcome.error_code = error.error_code.name
                outcome.message = error.message
            # Nothing of this document must stay pending in the next transaction.
            await self._uow.rollback()
            outcomes.append(outcome)
        return outcomes

    async def delete_document(self, document_id: UUID) -> None:
        """Delete a document, its chunks and its source; a missing source is harmless.

        Raises:
            DocumentNotFoundError: No document has this ID.
        """
        # Hold the row before reading its key: a concurrent replacement changes the
        # key, and a concurrent rebuild could store the source again.
        document = await self._uow.rag.get_document_header(document_id, lock=True)
        key = stored_source_key(document)
        await self._uow.rag.delete_document(document_id)
        async with self._changing_source(key, None):
            await self._uow.commit()

    async def _reuse(self, document: Document, domain: str | None) -> IndexationResult:
        """Keep the index of a known content; only its domain can change."""
        if domain is not None and domain != document.domain:
            await self._hold_domain(domain)
            document = await self._uow.rag.move_document(document.id, domain)
            await self._uow.commit()
        return _reused(document)

    async def _reuse_concurrent_upload(
        self, content_hash: str, domain: str | None
    ) -> IndexationResult:
        """Answer with the document that another request stored in the meantime."""
        await self._uow.rollback()
        stored = await self._uow.rag.get_document_by_hash(content_hash)
        if stored is None:
            raise DocumentNotFoundError(
                "The same file was indexed, then deleted, during this upload; "
                "send it again"
            )
        _require_indexed(stored)
        return await self._reuse(stored, domain)

    async def _refresh(
        self, current: Document, content: bytes, title: str, filename: str
    ) -> IndexationResult:
        """Handle a replacement by the same content: rebuild only what is stale.

        A stored original that is missing or altered is put back.
        """
        # The title of an image or a voice note is the text of its chunk.
        renamed = title != current.title
        if (
            is_stale(self._config, current)
            or current.storage_key is None
            or (renamed and is_media_document(current))
        ):
            return await self._rebuild(current, content, title, filename)
        current = await self._lock_unchanged(current)
        if renamed:
            current = await self._uow.rag.update_document(
                current.model_copy(update={"title": title})
            )
        async with self._changing_source(stored_source_key(current), content):
            await self._uow.commit()
        return _reused(current)

    async def _require_embedding_service(self) -> None:
        """Raise the error of the embedding service when it fails for any text.

        The proxy fails in the same way when the model behind it is down as when one
        text is too long: only a short text tells them apart. It is sent as a chunk, not
        as a question, to wait like the chunks for an overloaded proxy.
        """
        await self._uow.rollback()
        await self._embeddings.embed_documents(["reindex"])

    async def _reindex(self, document: Document) -> IndexationResult:
        """Rebuild a document from its original, after checking that it is intact."""
        details = {"document_id": str(document.id)}
        if document.storage_key is None:
            raise SourceMissingError(details=details)
        try:
            content = await self._storage.get(
                stored_source_key(document), max_bytes=self._config.MAX_UPLOAD_BYTES
            )
        except FileNotFoundError as error:
            raise SourceMissingError(details=details) from error
        except OSError as error:
            raise SourceUnreadableError(details=details) from error
        except DocumentLimitError as error:
            limit = self._config.MAX_UPLOAD_BYTES
            raise DocumentLimitError(
                f"The stored original exceeds RAG_MAX_UPLOAD_BYTES ({limit} bytes): "
                "raise the limit if it was lowered; if the file was altered, move it "
                "out of the storage and upload the right one with force=true",
                details={**details, "limit_bytes": limit},
            ) from error
        if hashlib.sha256(content).hexdigest() != document.content_hash:
            raise SourceAlteredError(details=details)
        logger.info("Reindexing document %s", document.id)
        return await self._rebuild(document, content, document.title)

    async def _rebuild(
        self,
        existing: Document,
        content: bytes,
        title: str,
        filename: str = "",
        domain: str | None = None,
    ) -> IndexationResult:
        """Index the same content again.

        The location and media type of the original stay, even when the incoming
        display name changes. A document that names no original gets this one.
        """
        if existing.storage_key is None:
            key = source_key(existing.id, existing.content_hash, filename)
        else:
            key = stored_source_key(existing)
        document = existing.model_copy(
            update={
                "title": title,
                "storage_key": key,
                "domain": domain or existing.domain,
            }
        )
        return await self._build(
            document, content, _reindexed_filename(key, filename), previous=existing
        )

    async def _build(
        self,
        document: Document,
        content: bytes,
        filename: str,
        previous: Document | None = None,
    ) -> IndexationResult:
        """Cut, embed and commit a document; ``previous`` is what it replaces."""
        started = time.perf_counter()
        media = get_media_format(filename)
        if media is None:
            sections = await self._parse(content, document.mime_type, filename)
        else:
            media.require_signature(content)
            document.mime_type = media.mime_type
            # One chunk for the whole file; its title is the only text to show.
            sections = [
                ParsedChunk(content=document.title, media_type=media.media_type)
            ]
        vectors, embedding_time_ms = await self._embed(sections, content, media)
        document = document.model_copy(
            update={
                "status": DocumentStatus.INDEXED,
                "chunk_count": len(sections),
                "leaf_count": len(vectors),
                **index_settings(self._config, is_media=media is not None),
            }
        )
        chunks = _build_chunks(document, sections, vectors)

        if previous is None:
            await self._hold_domain(document.domain)
            if not await self._uow.rag.create_document(document):
                return await self._reuse_concurrent_upload(
                    document.content_hash, document.domain
                )
            await self._uow.rag.add_chunks(document.id, chunks)
        else:
            locked = await self._lock_unchanged(previous)
            if document.title == previous.title != locked.title:
                # This request did not choose the title: do not undo a renaming.
                raise DocumentChangedError(details={"document_id": str(document.id)})
            if document.domain == previous.domain:
                # Nor the domain: a move made during the embedding stays.
                document.domain = locked.domain
            await self._hold_domain(document.domain)
            document = await self._uow.rag.update_document(document)
            await self._uow.rag.replace_chunks(document.id, chunks)
        async with self._changing_source(stored_source_key(document), content):
            await self._uow.commit()

        logger.info(
            "Document indexation completed in %.2fs", time.perf_counter() - started
        )
        return IndexationResult(
            document=document,
            outcome=(
                IndexationOutcome.CREATED
                if previous is None
                else IndexationOutcome.REBUILT
            ),
            chunk_count=len(chunks),
            embedding_time_ms=embedding_time_ms,
        )

    async def _hold_domain(self, domain: str | None) -> None:
        """Keep the domain until the commit, unless it was deleted meanwhile."""
        if domain is not None:
            await self._uow.rag.require_domain(domain, lock=True)

    async def _lock_unchanged(self, read: Document) -> Document:
        """Lock a document for writing, unless its content changed since it was read.

        Of two concurrent rebuilds, the second waits here, then sees and replaces the
        chunks of the first.
        """
        locked = await self._uow.rag.get_document_header(read.id, lock=True)
        if (locked.content_hash, locked.storage_key) != (
            read.content_hash,
            read.storage_key,
        ):
            raise DocumentChangedError(details={"document_id": str(read.id)})
        return locked

    async def _remove_replaced_source(self, document_id: UUID, key: str) -> None:
        """Delete the source of the content that was just replaced.

        The replacement is committed: a failure here only leaves a file that nothing
        uses. Under the row lock, a request that brings the old content back cannot
        store its source before this deletion.
        """
        try:
            try:
                current = await self._uow.rag.get_document_header(
                    document_id, lock=True
                )
            except DocumentNotFoundError:
                in_use = False
            else:
                in_use = current.storage_key == key
            if not in_use:
                with suppress(FileNotFoundError):
                    await self._storage.delete(key)
            await self._uow.rollback()
        except Exception:
            logger.warning("The replaced source %s was not deleted", key, exc_info=True)

    async def _check_upload(
        self, content: bytes, title: str, uri: str, filename: str
    ) -> str:
        """Refuse what cannot be indexed before any work, and return the hash."""
        validate_filename(filename)
        validate_text("title", title, MAX_TITLE_LENGTH)
        validate_text("uri", uri, MAX_URI_LENGTH)
        self._require_upload_size(content)
        await self._uow.require_embedding_schema()
        return hashlib.sha256(content).hexdigest()

    def _require_upload_size(self, content: bytes) -> None:
        limit = self._config.MAX_UPLOAD_BYTES
        if len(content) > limit:
            raise DocumentLimitError(
                f"Document exceeds the maximum upload size of {limit} bytes",
                details={"limit_bytes": limit},
            )

    async def _parse(
        self, content: bytes, mime_type: str, filename: str
    ) -> list[ParsedChunk]:
        """Extract the text and split it into sections, within the chunk limit."""
        text = await self._select_extractor(mime_type, filename).extract(content)
        sections = await self._chunker.split(
            text, max_chunks=self._config.MAX_CHUNKS_PER_DOC
        )
        if not sections:
            raise EmptyDocumentError()
        return sections

    async def _embed(
        self, sections: Sequence[ParsedChunk], content: bytes, media: MediaFormat | None
    ) -> tuple[dict[UUID, list[float]], float]:
        """Give each leaf its vector, and say how many milliseconds it took.

        The vector of an image or a voice note comes from the file, not from its title.
        No database connection is held meanwhile.
        """
        leaves = [section for section in sections if section.is_leaf]
        logger.info("Embedding %s leaves (%s total nodes)", len(leaves), len(sections))
        await self._uow.rollback()
        started = time.perf_counter()
        if media is None:
            vectors = await self._embeddings.embed_documents(
                [leaf.embedding_text for leaf in leaves]
            )
        else:
            vectors = [await self._embeddings.embed_media(content, media.mime_type)]
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info("Embeddings completed in %.0fms", elapsed_ms)
        return dict(zip((leaf.id for leaf in leaves), vectors, strict=True)), elapsed_ms

    def _changing_source(
        self, key: str, content: bytes | None
    ) -> AbstractAsyncContextManager[None]:
        return changing_source(
            self._storage, key, content, max_bytes=self._config.MAX_UPLOAD_BYTES
        )


def _reused(document: Document) -> IndexationResult:
    """The result of an upload that kept the chunks."""
    return IndexationResult(
        document=document,
        outcome=IndexationOutcome.REUSED,
        chunk_count=document.chunk_count,
    )


def _require_indexed(document: Document) -> None:
    """Refuse to reuse a document whose earlier indexing did not finish."""
    if document.status != DocumentStatus.INDEXED:
        raise DocumentNotIndexedError(
            details={
                "document_id": str(document.id),
                "status": document.status.value,
            }
        )


def _reindexed_filename(key: str, filename: str) -> str:
    """Prefer the new name, then the stored one."""
    stored = source_filename(key)
    filename = filename or stored
    if stored or is_markdown(filename):
        return filename
    # The oldest sources were stored without a name; they are Markdown too.
    return "source.md"


def _build_chunks(
    document: Document,
    sections: Sequence[ParsedChunk],
    vectors: Mapping[UUID, list[float]],
) -> list[Chunk]:
    """Attach the sections to their document; only the leaves have a vector."""
    return [
        Chunk(
            id=section.id,
            document_id=document.id,
            content=section.content,
            media_type=section.media_type,
            embedding=vectors.get(section.id),
            chunk_index=index,
            metadata=section.metadata,
            hierarchy=section.hierarchy,
        )
        for index, section in enumerate(sections)
    ]
