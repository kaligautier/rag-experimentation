"""What the RAG services need from the outside, whatever provides it.

``app.dependencies`` connects each port to its adapter.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from uuid import UUID

from app.services.rag.models import (
    Chunk,
    Document,
    DomainRecord,
    MediaType,
    ParsedChunk,
    SearchHit,
)


class RagRepositoryPort(ABC):
    """Port for RAG document and chunk persistence."""

    @abstractmethod
    async def create_document(self, document: Document) -> bool:
        """Create a document, unless another one already has the same content.

        Returns False in that case, after waiting for a transaction that is storing it.
        """

    @abstractmethod
    async def get_document(self, document_id: UUID) -> Document:
        """Get document by ID, with its chunks."""

    @abstractmethod
    async def get_document_header(
        self, document_id: UUID, *, lock: bool = False
    ) -> Document:
        """Get document by ID, without its chunks.

        ``lock`` makes the other writers of this document wait for the end of the
        transaction, and reads what the previous one committed.
        """

    @abstractmethod
    async def list_document_ids(self) -> list[UUID]:
        """List the ID of every document, the oldest first."""

    @abstractmethod
    async def get_document_by_hash(self, content_hash: str) -> Document | None:
        """Find an existing document by its content hash, without its chunks."""

    @abstractmethod
    async def list_documents(
        self, limit: int = 100, offset: int = 0, domain: str | None = None
    ) -> tuple[list[Document], int]:
        """List documents with pagination, without their chunks.

        A domain keeps its own documents only, in the list and in the total.

        Raises:
            DomainNotFoundError: The domain does not exist.
        """

    @abstractmethod
    async def update_document(self, document: Document) -> Document:
        """Update document metadata.

        Raises:
            DuplicateDocumentError: Another document holds the new content.
        """

    @abstractmethod
    async def move_document(self, document_id: UUID, domain: str) -> Document:
        """Change the domain of a document, and nothing else."""

    @abstractmethod
    async def delete_document(self, document_id: UUID) -> None:
        """Delete document and its chunks."""

    @abstractmethod
    async def add_chunks(self, document_id: UUID, chunks: Sequence[Chunk]) -> None:
        """Add chunks to a document, each parent before its children."""

    @abstractmethod
    async def replace_chunks(self, document_id: UUID, chunks: Sequence[Chunk]) -> None:
        """Replace a document's chunks inside the caller's transaction."""

    @abstractmethod
    async def get_chunks(self, chunk_ids: Sequence[UUID]) -> list[Chunk]:
        """Load linked parent contexts in a batch."""

    @abstractmethod
    async def find_documents_of_other_models(
        self, model: str, limit: int = 10
    ) -> list[Document]:
        """Find indexed documents that were built with a model other than this one."""

    @abstractmethod
    async def create_domain(self, domain: DomainRecord) -> bool:
        """Create an empty domain; returns False when it exists already."""

    @abstractmethod
    async def describe_domain(self, name: str, keywords: str | None) -> DomainRecord:
        """Replace the keywords of a domain, and return it with what it holds.

        Raises:
            DomainNotFoundError: The domain does not exist.
        """

    @abstractmethod
    async def list_domains(self) -> list[DomainRecord]:
        """List every domain by name, with what it holds."""

    @abstractmethod
    async def require_domain(self, name: str, *, lock: bool = False) -> None:
        """Refuse to go on without this domain.

        ``lock`` keeps it from being deleted until the end of the transaction.

        Raises:
            DomainNotFoundError: The domain does not exist.
        """

    @abstractmethod
    async def delete_domain(self, name: str) -> None:
        """Delete a domain that no document names.

        Raises:
            DomainNotFoundError: The domain does not exist.
            DomainNotEmptyError: Documents still name it.
        """

    @abstractmethod
    async def search(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int,
        similarity_threshold: float,
        media_type: MediaType | None = None,
        domain: str | None = None,
    ) -> list[SearchHit]:
        """Rank the indexed chunks by their similarity to a vector.

        A vector shorter than the stored ones is compared to their first dimensions.
        """


class RagUnitOfWork(ABC):
    """One transaction over the RAG data.

    Whoever opens it closes it, which rolls back everything that was not committed.
    """

    @property
    @abstractmethod
    def rag(self) -> RagRepositoryPort:
        """The repository whose reads and writes belong to this transaction."""

    @abstractmethod
    async def require_embedding_schema(self) -> None:
        """Refuse to go on when the stored vectors cannot be used."""

    @abstractmethod
    async def commit(self) -> None:
        """Make the changes durable."""

    @abstractmethod
    async def rollback(self) -> None:
        """Undo the changes and give the connection back until the next query."""


class EmbeddingsServicePort(ABC):
    """Port for embeddings: texts, images and sounds share one vector space."""

    @abstractmethod
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a list of documents."""

    @abstractmethod
    async def embed_media(self, content: bytes, mime_type: str) -> list[float]:
        """Embed one image or audio file."""
        pass

    @abstractmethod
    async def embed_query(
        self, text: str, dimensions: int | None = None
    ) -> list[float]:
        """Embed a query."""

    @abstractmethod
    async def close(self) -> None:
        """Release the provider's network resources."""


class ObjectStoragePort(ABC):
    """Port for object storage."""

    @abstractmethod
    async def get(self, key: str, *, max_bytes: int | None = None) -> bytes:
        """Get a file, rejecting oversized content before an unbounded read.

        Raises:
            FileNotFoundError: If the key does not exist.
        """

    @abstractmethod
    async def put(self, key: str, content: bytes) -> str:
        """Put file to storage, return path."""

    @abstractmethod
    async def delete(self, key: str) -> None:
        """Delete file from storage.

        Raises:
            FileNotFoundError: If the key does not exist.
        """


class TextExtractorPort(ABC):
    """Port for text extraction from documents."""

    @abstractmethod
    async def extract(self, content: bytes) -> str:
        """Extract text from document content."""


# Picks the extractor of a MIME type and a filename, or refuses the format.
ExtractorSelector = Callable[[str, str], TextExtractorPort]


class TextChunkerPort(ABC):
    """Port for text chunking."""

    @abstractmethod
    async def split(
        self, text: str, max_chunks: int | None = None
    ) -> list[ParsedChunk]:
        """Split text into chunks.

        Raises:
            DocumentLimitError: The text gives more than ``max_chunks`` chunks, or a
                heading is too long to repeat in each of them.
        """
