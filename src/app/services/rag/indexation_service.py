"""Document indexation service for RAG."""

import hashlib
import logging
import time
from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager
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
from app.services.rag.embedding_space import embedding_space, was_embedded_with
from app.services.rag.media import MediaFormat, get_media_format
from app.services.rag.models import (
    Chunk,
    Document,
    DocumentStatus,
    IndexationResult,
    ParsedChunk,
)
from app.utils.error import (
    DocumentLimitError,
    DocumentNotFoundError,
    DocumentNotIndexedError,
    EmptyDocumentError,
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
    ) -> IndexationResult:
        """Index a document and commit it together with its source file.

        Identical content is reused, unless it was embedded with another model or
        document prefix: its chunks are then rebuilt, as with force.

        The unit of work must have no pending changes: its read-only transaction ends
        before the embedding calls, so that they do not hold a pooled connection.

        Args:
            content: Document content
            title: Document title
            uri: Original URI/path
            mime_type: MIME type
            filename: Original filename
            force: Rebuild chunks and embeddings for an existing content hash

        Returns:
            IndexationResult with created flag and chunk count
        """
        started = time.perf_counter()
        validate_filename(filename)
        validate_text("title", title, MAX_TITLE_LENGTH)
        validate_text("uri", uri, MAX_URI_LENGTH)
        self._require_upload_size(content)
        await self._uow.require_embedding_schema()

        content_hash = hashlib.sha256(content).hexdigest()
        logger.info("Indexing document: %s (hash: %s)", title, content_hash)
        existing = await self._uow.rag.get_document_by_hash(content_hash)
        if existing is not None and not force:
            _require_indexed(existing)
            if was_embedded_with(self._config, existing):
                return _reused(existing)
            logger.info("Embedding settings changed; indexing %s again", existing.id)

        if existing is None:
            document = Document(
                title=title,
                uri=uri or f"file://{filename}",
                mime_type=mime_type,
                content_hash=content_hash,
            )
            key = source_key(document.id, content_hash, filename)
        else:
            # Rebuilding the index retains the original source's location and media
            # type, even when the incoming display name changes.
            document = existing.model_copy(update={"title": title})
            key = stored_source_key(existing)
            filename = _reindexed_filename(key, filename)

        media = get_media_format(filename)
        if media is None:
            sections = await self._parse(content, document.mime_type, filename)
        else:
            media.require_signature(content)
            document.mime_type = media.mime_type
            # One chunk for the whole file; its title is the only text to show.
            sections = [ParsedChunk(content=title, media_type=media.media_type)]
        vectors, embedding_time_ms = await self._embed(sections, content, media)
        document = self._as_indexed(document, key, len(sections), len(vectors))
        chunks = _build_chunks(document, sections, vectors)

        if existing is None:
            if not await self._uow.rag.create_document(document):
                return await self._reuse_concurrent_upload(content_hash)
            await self._uow.rag.add_chunks(document.id, chunks)
        else:
            document = await self._uow.rag.update_document(document)
            await self._uow.rag.replace_chunks(document.id, chunks)
        async with self._changing_source(key, content):
            await self._uow.commit()

        logger.info(
            "Document indexation completed in %.2fs", time.perf_counter() - started
        )
        return IndexationResult(
            document=document,
            created=existing is None,
            chunk_count=len(chunks),
            embedding_time_ms=embedding_time_ms,
        )

    async def delete_document(self, document_id: UUID) -> None:
        """Delete a document, its chunks and its source; a missing source is harmless.

        Raises:
            DocumentNotFoundError: No document has this ID.
        """
        document = await self._uow.rag.get_document(document_id)
        key = stored_source_key(document)
        # Match indexing: hold the row lock before changing source bytes so a
        # concurrent forced reindex cannot recreate a source after deletion.
        await self._uow.rag.delete_document(document_id)
        async with self._changing_source(key, None):
            await self._uow.commit()

    async def _reuse_concurrent_upload(self, content_hash: str) -> IndexationResult:
        """Answer with the document that another request stored in the meantime."""
        await self._uow.rollback()
        stored = await self._uow.rag.get_document_by_hash(content_hash)
        if stored is None:
            raise DocumentNotFoundError(
                "The same file was indexed, then deleted, during this upload; "
                "send it again"
            )
        _require_indexed(stored)
        return _reused(stored)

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

    def _as_indexed(
        self, document: Document, key: str, chunk_count: int, leaf_count: int
    ) -> Document:
        """Record what the index of this document now holds and how it was built."""
        return document.model_copy(
            update={
                "status": DocumentStatus.INDEXED,
                "chunk_count": chunk_count,
                "leaf_count": leaf_count,
                "storage_key": key,
                **embedding_space(self._config),
            }
        )

    def _changing_source(
        self, key: str, content: bytes | None
    ) -> AbstractAsyncContextManager[None]:
        return changing_source(
            self._storage, key, content, max_bytes=self._config.MAX_UPLOAD_BYTES
        )


def _reused(document: Document) -> IndexationResult:
    """The result of an upload that changed nothing."""
    return IndexationResult(
        document=document, created=False, chunk_count=document.chunk_count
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
