"""RAG repository implementation using SQLAlchemy."""

import logging
from typing import Sequence
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import cast, delete, desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.adapters.persistence.entities import RagChunkEntity, RagDocumentEntity
from app.ports.rag import RagRepositoryPort
from app.services.rag.models import (
    Chunk,
    ChunkHierarchy,
    Document,
    DocumentStatus,
    SearchHit,
    SearchParameters,
)
from app.utils.error import ConfigurationError, DocumentNotFoundError

logger = logging.getLogger(__name__)


class RagRepository(RagRepositoryPort):
    """SQLAlchemy-based RAG repository.

    Embeddings are write-only: reads return chunks with ``embedding=None``.
    """

    def __init__(self, session: AsyncSession):
        """Initialize repository with async session."""
        self.session = session

    async def create_document(self, document: Document) -> Document:
        """Create a new document."""
        entity = RagDocumentEntity(
            id=document.id,
            title=document.title,
            uri=document.uri,
            mime_type=document.mime_type,
            content_hash=document.content_hash,
            doc_metadata=document.metadata,
            status=document.status.value,
            chunk_count=document.chunk_count,
            created_at=document.created_at,
            updated_at=document.updated_at,
        )
        self.session.add(entity)
        await self.session.flush()  # Flush to get any DB-generated values
        logger.info("Created document: %s", document.id)
        return document

    async def get_document(self, document_id: UUID) -> Document:
        """Get document by ID with chunks."""
        stmt = (
            select(RagDocumentEntity)
            .where(RagDocumentEntity.id == document_id)
            .options(selectinload(RagDocumentEntity.chunks))
            # Bulk chunk replacement must refresh already-loaded collections.
            .execution_options(populate_existing=True)
        )
        result = await self.session.execute(stmt)
        entity = result.scalar_one_or_none()

        if not entity:
            raise DocumentNotFoundError(
                f"Document not found: {document_id}",
                details={"document_id": str(document_id)},
            )

        return self._entity_to_model(entity, entity.chunks)

    async def list_documents(
        self, limit: int = 100, offset: int = 0
    ) -> tuple[list[Document], int]:
        """List documents with pagination, without their chunks."""
        # Count total
        count_stmt = select(func.count(RagDocumentEntity.id))
        count_result = await self.session.execute(count_stmt)
        total = count_result.scalar() or 0

        # Fetch paginated; the id tie-breaker keeps pages stable.
        stmt = (
            select(RagDocumentEntity)
            .order_by(desc(RagDocumentEntity.created_at), RagDocumentEntity.id)
            .limit(limit)
            .offset(offset)
        )
        result = await self.session.execute(stmt)
        entities = result.scalars().all()

        documents = [self._entity_to_model(entity) for entity in entities]
        return documents, total

    async def get_document_by_hash(self, content_hash: str) -> Document | None:
        """Find a previously indexed document, without its chunks."""
        result = await self.session.execute(
            select(RagDocumentEntity).where(
                RagDocumentEntity.content_hash == content_hash
            )
        )
        entity = result.scalar_one_or_none()
        return self._entity_to_model(entity) if entity is not None else None

    async def update_document(self, document: Document) -> Document:
        """Update document metadata and return it with the stored timestamp."""
        entity = await self.session.get(RagDocumentEntity, document.id)
        if not entity:
            raise DocumentNotFoundError(
                f"Document not found: {document.id}",
                details={"document_id": str(document.id)},
            )

        entity.title = document.title
        entity.doc_metadata = document.metadata
        entity.status = document.status.value
        entity.chunk_count = document.chunk_count

        await self.session.flush()
        logger.info("Updated document: %s", document.id)
        return document.model_copy(update={"updated_at": entity.updated_at})

    async def delete_document(self, document_id: UUID) -> None:
        """Delete document; the foreign key cascade deletes its chunks."""
        entity = await self.session.get(RagDocumentEntity, document_id)
        if not entity:
            raise DocumentNotFoundError(
                f"Document not found: {document_id}",
                details={"document_id": str(document_id)},
            )

        await self.session.delete(entity)
        await self.session.flush()
        logger.info("Deleted document: %s", document_id)

    async def add_chunks(self, document_id: UUID, chunks: Sequence[Chunk]) -> None:
        """Add chunks to document."""
        self._require_owner(document_id, chunks)
        chunk_entities = [
            RagChunkEntity(
                id=chunk.id,
                document_id=document_id,
                content=chunk.content,
                media_type=chunk.media_type.value,
                embedding=chunk.embedding,
                chunk_index=chunk.chunk_index,
                chunk_metadata={
                    **chunk.metadata,
                    **(
                        {"hierarchy": chunk.hierarchy.model_dump(mode="json")}
                        if chunk.hierarchy
                        else {}
                    ),
                },
                created_at=chunk.created_at,
            )
            for chunk in chunks
        ]
        self.session.add_all(chunk_entities)
        await self.session.flush()
        logger.info("Added %s chunks to document %s", len(chunk_entities), document_id)

    async def get_chunks(self, chunk_ids: Sequence[UUID]) -> list[Chunk]:
        """Load linked parent contexts in a batch."""
        if not chunk_ids:
            return []
        entities = await self.session.scalars(
            select(RagChunkEntity).where(RagChunkEntity.id.in_(chunk_ids))
        )
        return [self._chunk_to_model(entity) for entity in entities]

    async def find_other_embedding_model(self, model: str) -> str | None:
        """Name a model, other than this one, that indexed documents were built with.

        Documents that record no model are left out: SQL compares NULL to nothing.
        """
        stored = RagDocumentEntity.doc_metadata["embedding_model"].astext
        return await self.session.scalar(
            select(stored)
            .where(
                RagDocumentEntity.status == DocumentStatus.INDEXED.value,
                stored != model,
            )
            .limit(1)
        )

    async def search(
        self, parameters: SearchParameters, query_embedding: Sequence[float]
    ) -> list[SearchHit]:
        """Rank indexed chunks by cosine similarity using pgvector's <=> operator."""
        dimensions = parameters.embedding_dimensions or len(query_embedding)
        if len(query_embedding) != dimensions:
            raise ConfigurationError(
                "Query embedding dimension does not match requested search dimension",
                details={"embedding": len(query_embedding), "requested": dimensions},
            )
        stored_prefix = cast(
            func.subvector(RagChunkEntity.embedding, 1, dimensions),
            Vector(dimensions),
        )
        distance = stored_prefix.cosine_distance(query_embedding)
        similarity = (1 - distance).label("similarity_score")
        statement = (
            select(RagChunkEntity, RagDocumentEntity, similarity)
            .join(RagDocumentEntity, RagChunkEntity.document_id == RagDocumentEntity.id)
            .where(
                RagDocumentEntity.status == DocumentStatus.INDEXED.value,
                RagChunkEntity.embedding.is_not(None),
            )
        )
        if parameters.similarity_threshold > 0:
            statement = statement.where(similarity >= parameters.similarity_threshold)
        if parameters.country_code is not None:
            statement = statement.where(
                RagDocumentEntity.doc_metadata["country_code"].astext
                == parameters.country_code
            )
        if parameters.media_type is not None:
            statement = statement.where(
                RagChunkEntity.media_type == parameters.media_type.value
            )
        statement = statement.order_by(
            distance, RagChunkEntity.document_id, RagChunkEntity.chunk_index
        ).limit(parameters.top_k)
        result = await self.session.execute(statement)
        return [
            SearchHit(
                document_id=document.id,
                document_title=document.title,
                chunk_id=chunk.id,
                chunk_content=chunk.content,
                media_type=chunk.media_type,
                chunk_index=chunk.chunk_index,
                similarity_score=float(score),
                hierarchy=(chunk.chunk_metadata or {}).get("hierarchy"),
                matched_chunk_ids=[chunk.id],
                document_metadata=document.doc_metadata or {},
                # Document keys win: hits report the metadata that filters use.
                metadata={
                    **{
                        k: v
                        for k, v in (chunk.chunk_metadata or {}).items()
                        if k != "hierarchy"
                    },
                    **(document.doc_metadata or {}),
                },
            )
            for chunk, document, score in result.all()
        ]

    async def replace_chunks(self, document_id: UUID, chunks: Sequence[Chunk]) -> None:
        """Replace indexed sections atomically when the caller commits."""
        self._require_owner(document_id, chunks)
        await self.session.execute(
            delete(RagChunkEntity).where(RagChunkEntity.document_id == document_id)
        )
        await self.add_chunks(document_id, chunks)

    @staticmethod
    def _require_owner(document_id: UUID, chunks: Sequence[Chunk]) -> None:
        """Refuse chunks built for another document before writing anything."""
        foreign = sorted(
            {str(chunk.document_id) for chunk in chunks} - {str(document_id)}
        )
        if foreign:
            raise ValueError(
                f"Chunks for document {document_id} reference documents {foreign}"
            )

    @staticmethod
    def _chunk_to_model(chunk: RagChunkEntity) -> Chunk:
        metadata = dict(chunk.chunk_metadata or {})
        hierarchy = metadata.pop("hierarchy", None)
        return Chunk(
            id=chunk.id,
            document_id=chunk.document_id,
            content=chunk.content,
            media_type=chunk.media_type,
            chunk_index=chunk.chunk_index,
            metadata=metadata,
            hierarchy=ChunkHierarchy.model_validate(hierarchy) if hierarchy else None,
            created_at=chunk.created_at,
        )

    def _entity_to_model(
        self, entity: RagDocumentEntity, chunks: Sequence[RagChunkEntity] = ()
    ) -> Document:
        """Convert ORM entity to domain model with the chunks the caller loaded."""
        models = sorted(
            (self._chunk_to_model(chunk) for chunk in chunks),
            key=lambda chunk: chunk.chunk_index,
        )
        return Document(
            id=entity.id,
            title=entity.title,
            uri=entity.uri,
            mime_type=entity.mime_type,
            content_hash=entity.content_hash,
            metadata=entity.doc_metadata or {},
            status=entity.status,
            chunk_count=entity.chunk_count,
            created_at=entity.created_at,
            updated_at=entity.updated_at,
            chunks=models,
        )
