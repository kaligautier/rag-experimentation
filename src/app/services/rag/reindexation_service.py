"""Document reindexation service for RAG."""

import hashlib
import logging
from uuid import UUID

from app.config.settings import RagSettings
from app.ports.rag import EmbeddingsServicePort, ObjectStoragePort, RagUnitOfWork
from app.services.rag.document_source import stored_source_key
from app.services.rag.embedding_space import is_stale
from app.services.rag.indexation_service import IndexationService
from app.services.rag.models import (
    Document,
    IndexationResult,
    ReindexOutcome,
    ReindexStatus,
)
from app.utils.error import (
    AppError,
    ConfigurationError,
    DocumentLimitError,
    EmbeddingError,
    EmbeddingTimeoutError,
    EmbeddingUnavailableError,
    SourceAlteredError,
    SourceMissingError,
    SourceUnreadableError,
)

logger = logging.getLogger(__name__)


class ReindexationService:
    """Service for rebuilding documents from their originals, with the current settings.

    The indexing service it receives must have the same unit of work: it commits each
    rebuilt document.
    """

    def __init__(
        self,
        indexation: IndexationService,
        uow: RagUnitOfWork,
        embeddings: EmbeddingsServicePort,
        storage: ObjectStoragePort,
        config: RagSettings,
    ):
        self._indexation = indexation
        self._uow = uow
        self._embeddings = embeddings
        self._storage = storage
        self._config = config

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

    async def _require_embedding_service(self) -> None:
        """Raise the error of the embedding service when it fails for any text.

        The proxy fails in the same way when the model behind it is down as when one
        text is too long: only a short text tells them apart. It is sent as a chunk, not
        as a question, to wait like the chunks for an overloaded proxy.
        """
        await self._uow.rollback()
        await self._embeddings.embed_documents(["reindex"])

    async def _reindex(self, document: Document) -> IndexationResult:
        content = await self._read_original(document)
        logger.info("Reindexing document %s", document.id)
        return await self._indexation.rebuild_document(
            document, content, document.title
        )

    async def _read_original(self, document: Document) -> bytes:
        """Read the stored file of a document, after checking that it is intact."""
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
        return content
