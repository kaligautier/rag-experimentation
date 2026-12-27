"""RAG repository implementation using SQLAlchemy."""

import logging
from collections import defaultdict
from collections.abc import Sequence
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import ColumnElement, Select, cast, delete, desc, func, select, update
from sqlalchemy.dialects.postgresql import aggregate_order_by, insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased, selectinload

from app.adapters.persistence.entities import (
    RagChunkEntity,
    RagDocumentEntity,
    RagDomainEntity,
)
from app.config.settings import settings
from app.ports.rag import RagRepositoryPort
from app.services.rag.models import (
    Chunk,
    ChunkHierarchy,
    ChunkMetadata,
    Document,
    DocumentStatus,
    DomainRecord,
    SearchHit,
    SearchParameters,
)
from app.utils.error import (
    ConfigurationError,
    DocumentNotFoundError,
    DomainNotEmptyError,
    DomainNotFoundError,
    DuplicateDocumentError,
)

logger = logging.getLogger(__name__)


def _total_chunks() -> ColumnElement[int]:
    """The chunks of the selected documents, 0 without any document."""
    return func.coalesce(func.sum(RagDocumentEntity.chunk_count), 0)


def _domains_and_counts() -> Select:
    """The fields of a DomainRecord, one row per domain, even for an empty one."""
    return (
        select(
            RagDomainEntity.name,
            RagDomainEntity.keywords,
            RagDomainEntity.created_at,
            func.count(RagDocumentEntity.id).label("document_count"),
            _total_chunks().label("chunk_count"),
        )
        .outerjoin(RagDocumentEntity, RagDocumentEntity.domain == RagDomainEntity.name)
        .group_by(RagDomainEntity.name)
    )


class RagRepository(RagRepositoryPort):
    """SQLAlchemy-based RAG repository.

    Embeddings are write-only: reads return chunks with ``embedding=None``.
    """

    def __init__(self, session: AsyncSession):
        """Initialize repository with async session."""
        self.session = session

    async def create_document(self, document: Document) -> bool:
        """Create a document, unless another one already has the same content.

        PostgreSQL waits for a transaction that is storing the same content: two
        simultaneous uploads give one document, not a violated constraint.
        """
        statement = insert(RagDocumentEntity).values(
            id=document.id,
            title=document.title,
            uri=document.uri,
            mime_type=document.mime_type,
            content_hash=document.content_hash,
            domain=document.domain,
            status=document.status.value,
            chunk_count=document.chunk_count,
            leaf_count=document.leaf_count,
            embedding_model=document.embedding_model,
            embedding_document_prefix=document.embedding_document_prefix,
            chunk_size=document.chunk_size,
            chunk_overlap=document.chunk_overlap,
            chunker_version=document.chunker_version,
            storage_key=document.storage_key,
            created_at=document.created_at,
            updated_at=document.updated_at,
        )
        created = await self.session.scalar(
            statement.on_conflict_do_nothing(
                index_elements=[RagDocumentEntity.content_hash]
            ).returning(RagDocumentEntity.id)
        )
        if created is None:
            return False
        logger.info("Created document: %s", document.id)
        return True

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
        entity = self._require_found(result.scalar_one_or_none(), document_id)
        return self._entity_to_model(entity, entity.chunks)

    async def get_document_header(
        self, document_id: UUID, *, lock: bool = False
    ) -> Document:
        """Get document by ID, without its chunks."""
        return self._entity_to_model(await self._load_document(document_id, lock=lock))

    async def list_document_ids(self) -> list[UUID]:
        """List the ID of every document, the oldest first."""
        ids = await self.session.scalars(
            select(RagDocumentEntity.id).order_by(
                RagDocumentEntity.created_at, RagDocumentEntity.id
            )
        )
        return list(ids)

    async def list_documents(
        self, limit: int = 100, offset: int = 0, domain: str | None = None
    ) -> tuple[list[Document], int]:
        """List documents with pagination, without their chunks."""
        selected = []
        if domain is not None:
            await self.require_domain(domain)
            selected.append(RagDocumentEntity.domain == domain)

        # Count total
        count_stmt = select(func.count(RagDocumentEntity.id)).where(*selected)
        count_result = await self.session.execute(count_stmt)
        total = count_result.scalar() or 0

        # Fetch paginated; the id tie-breaker keeps pages stable.
        stmt = (
            select(RagDocumentEntity)
            .where(*selected)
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
        """Update what indexing changes and return it with the stored timestamp."""
        entity = await self._load_document(document.id, lock=True)
        entity.title = document.title
        entity.uri = document.uri
        entity.mime_type = document.mime_type
        entity.content_hash = document.content_hash
        entity.domain = document.domain
        entity.status = document.status.value
        entity.chunk_count = document.chunk_count
        entity.leaf_count = document.leaf_count
        entity.embedding_model = document.embedding_model
        entity.embedding_document_prefix = document.embedding_document_prefix
        entity.chunk_size = document.chunk_size
        entity.chunk_overlap = document.chunk_overlap
        entity.chunker_version = document.chunker_version
        entity.storage_key = document.storage_key

        try:
            await self.session.flush()
        except IntegrityError as error:
            # The hash is the only unique value written here: another request took it
            # after the service looked for it.
            raise DuplicateDocumentError() from error
        logger.info("Updated document: %s", document.id)
        return document.model_copy(update={"updated_at": entity.updated_at})

    async def move_document(self, document_id: UUID, domain: str) -> Document:
        """Change the domain of a document, and nothing else."""
        entity = await self._load_document(document_id, lock=True)
        entity.domain = domain
        await self.session.flush()
        logger.info("Moved document %s to the domain %s", document_id, domain)
        return self._entity_to_model(entity)

    async def delete_document(self, document_id: UUID) -> None:
        """Delete document; the foreign key cascade deletes its chunks."""
        entity = await self._load_document(document_id, lock=True)
        await self.session.delete(entity)
        await self.session.flush()
        logger.info("Deleted document: %s", document_id)

    async def add_chunks(self, document_id: UUID, chunks: Sequence[Chunk]) -> None:
        """Add chunks to a document, each parent before its children."""
        self._require_owner(document_id, chunks)
        chunk_entities = [
            RagChunkEntity(
                id=chunk.id,
                document_id=document_id,
                content=chunk.content,
                media_type=chunk.media_type.value,
                embedding=chunk.embedding,
                chunk_index=chunk.chunk_index,
                **chunk.metadata.model_dump(),
                parent_id=chunk.hierarchy.parent_id,
                level=chunk.hierarchy.level,
                token_count=chunk.hierarchy.token_count,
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
        child = aliased(RagChunkEntity)
        child_ids = (
            select(func.array_agg(aggregate_order_by(child.id, child.chunk_index)))
            .where(child.parent_id == RagChunkEntity.id)
            .scalar_subquery()
        )
        rows = await self.session.execute(
            select(RagChunkEntity, child_ids).where(RagChunkEntity.id.in_(chunk_ids))
        )
        return [self._chunk_to_model(chunk, children or []) for chunk, children in rows]

    async def find_documents_of_other_models(
        self, model: str, limit: int = 10
    ) -> list[Document]:
        """Find indexed documents that were built with a model other than this one.

        Documents that record no model are left out: SQL compares NULL to nothing.
        """
        entities = await self.session.scalars(
            select(RagDocumentEntity)
            .where(
                RagDocumentEntity.status == DocumentStatus.INDEXED.value,
                RagDocumentEntity.embedding_model != model,
            )
            .order_by(RagDocumentEntity.created_at, RagDocumentEntity.id)
            .limit(limit)
        )
        return [self._entity_to_model(entity) for entity in entities]

    async def create_domain(self, domain: DomainRecord) -> bool:
        """Create an empty domain; two simultaneous requests create one."""
        created = await self.session.scalar(
            insert(RagDomainEntity)
            .values(
                name=domain.name,
                keywords=domain.keywords,
                created_at=domain.created_at,
            )
            .on_conflict_do_nothing(index_elements=[RagDomainEntity.name])
            .returning(RagDomainEntity.name)
        )
        if created is None:
            return False
        logger.info("Created domain: %s", domain.name)
        return True

    async def describe_domain(self, name: str, keywords: str | None) -> DomainRecord:
        """Replace the keywords of a domain, and nothing else."""
        described = await self.session.scalar(
            update(RagDomainEntity)
            .where(RagDomainEntity.name == name)
            .values(keywords=keywords)
            .returning(RagDomainEntity.name)
        )
        if described is None:
            raise DomainNotFoundError(details={"domain": name})
        logger.info("Changed the keywords of the domain: %s", name)
        rows = await self.session.execute(
            _domains_and_counts().where(RagDomainEntity.name == name)
        )
        return DomainRecord(**rows.mappings().one())

    async def list_domains(self) -> list[DomainRecord]:
        """List every domain by name; an empty one counts zero documents."""
        rows = await self.session.execute(
            _domains_and_counts().order_by(RagDomainEntity.name)
        )
        return [DomainRecord(**row) for row in rows.mappings()]

    async def require_domain(self, name: str, *, lock: bool = False) -> None:
        """Refuse to go on without this domain."""
        statement = select(RagDomainEntity.name).where(RagDomainEntity.name == name)
        if lock:
            # The lock that PostgreSQL itself takes to check the foreign key: uploads
            # share it, and only a deletion waits.
            statement = statement.with_for_update(read=True, key_share=True)
        if await self.session.scalar(statement) is None:
            raise DomainNotFoundError(details={"domain": name})

    async def delete_domain(self, name: str) -> None:
        """Delete a domain that no document names.

        The lock waits for the uploads that hold the domain, so that the count sees
        their documents, and makes the next ones wait for the end of this deletion.
        """
        domain = await self.session.get(
            RagDomainEntity, name, with_for_update=True, populate_existing=True
        )
        if domain is None:
            raise DomainNotFoundError(details={"domain": name})
        documents, chunks = (
            await self.session.execute(
                select(func.count(RagDocumentEntity.id), _total_chunks()).where(
                    RagDocumentEntity.domain == name
                )
            )
        ).one()
        if documents:
            raise DomainNotEmptyError(
                details={
                    "domain": name,
                    "document_count": documents,
                    "chunk_count": chunks,
                }
            )
        await self.session.delete(domain)
        await self.session.flush()
        logger.info("Deleted domain: %s", name)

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
        stored = RagChunkEntity.embedding
        if dimensions != settings.rag.EMBEDDING_DIMENSIONS:
            # subvector() needs pgvector 0.7: call it only for a shorter comparison.
            stored = cast(func.subvector(stored, 1, dimensions), Vector(dimensions))
        distance = stored.cosine_distance(query_embedding)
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
        if parameters.media_type is not None:
            statement = statement.where(
                RagChunkEntity.media_type == parameters.media_type.value
            )
        if parameters.domain is not None:
            statement = statement.where(RagDocumentEntity.domain == parameters.domain)
        statement = statement.order_by(
            distance, RagChunkEntity.document_id, RagChunkEntity.chunk_index
        ).limit(parameters.top_k)
        result = await self.session.execute(statement)
        return [
            SearchHit(
                document_id=document.id,
                document_title=document.title,
                domain=document.domain,
                chunk_id=chunk.id,
                chunk_content=chunk.content,
                media_type=chunk.media_type,
                chunk_index=chunk.chunk_index,
                similarity_score=float(score),
                metadata=ChunkMetadata.model_validate(chunk),
                # Only the leaves have a vector to match: they have no children.
                hierarchy=self._hierarchy(chunk, child_ids=[]),
                matched_chunk_ids=[chunk.id],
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

    async def _load_document(
        self, document_id: UUID, *, lock: bool
    ) -> RagDocumentEntity:
        """Read what is committed now, whatever this session loaded before.

        ``lock`` keeps other transactions from changing the document. Writing the same
        values sends no UPDATE, so only an explicit lock makes two forced uploads
        replace the chunks one after the other.
        """
        entity = await self.session.get(
            RagDocumentEntity,
            document_id,
            with_for_update=lock,
            populate_existing=True,
        )
        return self._require_found(entity, document_id)

    @staticmethod
    def _require_found(
        entity: RagDocumentEntity | None, document_id: UUID
    ) -> RagDocumentEntity:
        if entity is None:
            raise DocumentNotFoundError(
                f"Document not found: {document_id}",
                details={"document_id": str(document_id)},
            )
        return entity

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
    def _hierarchy(chunk: RagChunkEntity, child_ids: list[UUID]) -> ChunkHierarchy:
        return ChunkHierarchy(
            parent_id=chunk.parent_id,
            child_ids=child_ids,
            level=chunk.level,
            token_count=chunk.token_count,
        )

    def _chunk_to_model(self, chunk: RagChunkEntity, child_ids: list[UUID]) -> Chunk:
        return Chunk(
            id=chunk.id,
            document_id=chunk.document_id,
            content=chunk.content,
            media_type=chunk.media_type,
            chunk_index=chunk.chunk_index,
            metadata=ChunkMetadata.model_validate(chunk),
            hierarchy=self._hierarchy(chunk, child_ids),
            created_at=chunk.created_at,
        )

    def _entity_to_model(
        self, entity: RagDocumentEntity, chunks: Sequence[RagChunkEntity] = ()
    ) -> Document:
        """Convert ORM entity to domain model with the chunks the caller loaded."""
        chunks = sorted(chunks, key=lambda chunk: chunk.chunk_index)
        child_ids: dict[UUID | None, list[UUID]] = defaultdict(list)
        for chunk in chunks:
            child_ids[chunk.parent_id].append(chunk.id)
        return Document(
            id=entity.id,
            title=entity.title,
            uri=entity.uri,
            mime_type=entity.mime_type,
            content_hash=entity.content_hash,
            domain=entity.domain,
            status=entity.status,
            chunk_count=entity.chunk_count,
            leaf_count=entity.leaf_count,
            embedding_model=entity.embedding_model,
            embedding_document_prefix=entity.embedding_document_prefix,
            chunk_size=entity.chunk_size,
            chunk_overlap=entity.chunk_overlap,
            chunker_version=entity.chunker_version,
            storage_key=entity.storage_key,
            created_at=entity.created_at,
            updated_at=entity.updated_at,
            chunks=[
                self._chunk_to_model(chunk, child_ids[chunk.id]) for chunk in chunks
            ],
        )
