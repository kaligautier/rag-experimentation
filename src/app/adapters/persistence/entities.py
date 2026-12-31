"""SQLAlchemy ORM entities for RAG domain models.

Liquibase owns the schema; these mappings mirror it so tests can build the same
tables with ``create_all``. The Liquibase integration suite checks they match.
"""

import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, declarative_base, mapped_column, relationship

from app.config.settings import RagSettings
from app.services.rag.models import MediaType, naive_utcnow

Base = declarative_base()


class RagDomainEntity(Base):
    """ORM entity for DomainRecord."""

    __tablename__ = "rag_domains"

    name: Mapped[str] = mapped_column(String(50), primary_key=True)
    keywords: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=naive_utcnow
    )


class RagDocumentEntity(Base):
    """ORM entity for Document."""

    __tablename__ = "rag_documents"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    uri: Mapped[str] = mapped_column(String(1000), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(50), nullable=False)
    content_hash: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True
    )
    # No cascade: the database refuses to delete a domain that still has documents.
    domain: Mapped[str | None] = mapped_column(
        String(50), ForeignKey("rag_domains.name", name="fk_rag_documents_domain")
    )
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    leaf_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embedding_model: Mapped[str | None] = mapped_column(Text)
    embedding_document_prefix: Mapped[str | None] = mapped_column(Text)
    chunk_size: Mapped[int | None] = mapped_column(Integer)
    chunk_overlap: Mapped[int | None] = mapped_column(Integer)
    chunker_version: Mapped[int | None] = mapped_column(Integer)
    storage_key: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=naive_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=naive_utcnow, onupdate=naive_utcnow
    )

    # Loaded only on request; the database deletes chunks with their document.
    chunks: Mapped[list["RagChunkEntity"]] = relationship(
        "RagChunkEntity",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )

    __table_args__ = (
        Index("ix_rag_documents_status", "status"),
        Index("ix_rag_documents_created_at", "created_at"),
    )


class RagChunkEntity(Base):
    """ORM entity for Chunk."""

    __tablename__ = "rag_chunks"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(
            "rag_documents.id", name="fk_rag_chunks_document_id", ondelete="CASCADE"
        ),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    media_type: Mapped[str] = mapped_column(
        String(20), nullable=False, server_default=MediaType.TEXT.value
    )
    # Write-only: reads never need vectors, which transfer as ~40 KB of text each.
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(RagSettings.EMBEDDING_DIMENSIONS),
        nullable=True,
        deferred=True,
        deferred_raiseload=True,
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    header_path: Mapped[str] = mapped_column(Text, nullable=False, default="/")
    section_title: Mapped[str | None] = mapped_column(Text)
    header_level: Mapped[int | None] = mapped_column(Integer)
    parent_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("rag_chunks.id", name="fk_rag_chunks_parent_id", ondelete="CASCADE"),
    )
    level: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=naive_utcnow
    )

    # Relationship back to document; async code must load it explicitly.
    document: Mapped["RagDocumentEntity"] = relationship(
        "RagDocumentEntity", back_populates="chunks", lazy="raise"
    )

    __table_args__ = (
        Index("ix_rag_chunks_document_index", "document_id", "chunk_index"),
        Index("ix_rag_chunks_parent_id", "parent_id"),
    )
