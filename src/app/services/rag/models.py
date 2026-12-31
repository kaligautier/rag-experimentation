"""Domain models for RAG (Retrieval-Augmented Generation)."""

from datetime import UTC, datetime
from enum import Enum
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
)

from app.config.settings import RagSettings


def naive_utcnow() -> datetime:
    """Return the current UTC time without tzinfo, as ``datetime.utcnow`` did.

    Stored timestamps are naive (``TIMESTAMP WITHOUT TIME ZONE``); keep them so.
    """
    return datetime.now(UTC).replace(tzinfo=None)


class DocumentStatus(str, Enum):
    """Document processing status."""

    INDEXED = "indexed"
    PENDING = "pending"
    FAILED = "failed"


class MediaType(str, Enum):
    """What a chunk's vector represents, unlike its document's MIME type."""

    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


# What a question can get instead of a domain; no domain can have these names.
# "Out of domain": the model is not sure enough of its answer.
OUT_OF_DOMAIN = "OOD"
# The model is sure that no domain covers the subject.
NOT_COVERED = "hors-sujet"


def _refuse_reserved_name(name: str) -> str:
    if name in (OUT_OF_DOMAIN.lower(), NOT_COVERED):
        raise ValueError(f"{name} is reserved: choose another name")
    return name


# The subject of a document. In lowercase, so that "GR20" and "gr20" are one domain.
Domain = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        to_lower=True,
        max_length=50,
        pattern=r"^[A-Za-z0-9]+(-[A-Za-z0-9]+)*$",
    ),
    AfterValidator(_refuse_reserved_name),
]


# What a decision model reads to recognise the questions of a domain. It chooses better
# from a few words than from a sentence, hence the short limit.
DomainKeywords = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=100,
        # PostgreSQL cannot store a NUL character, and the others have no use here.
        pattern=r"^[^\x00-\x1f\x7f]+$",
    ),
]


class DomainRecord(BaseModel):
    """A domain that documents can belong to, and what it holds."""

    name: Domain
    keywords: DomainKeywords | None = None
    document_count: int = 0
    chunk_count: int = 0
    created_at: datetime = Field(default_factory=naive_utcnow)


class ChunkHierarchy(BaseModel):
    """Links between a context node and its direct children."""

    parent_id: UUID | None = None
    child_ids: list[UUID] = Field(default_factory=list)
    level: int = Field(default=0, ge=0)
    token_count: int = Field(default=0, ge=0)


class ChunkMetadata(BaseModel):
    """Where a chunk stands among the headings of its document."""

    model_config = ConfigDict(frozen=True, from_attributes=True)

    header_path: str = Field(default="/", description="Titles above the section")
    section_title: str | None = None
    header_level: int | None = None


class ParsedChunk(BaseModel):
    """A Markdown context, a searchable leaf section, or a whole media file."""

    id: UUID = Field(default_factory=uuid4)
    content: str
    media_type: MediaType = MediaType.TEXT
    metadata: ChunkMetadata = Field(default_factory=ChunkMetadata)
    hierarchy: ChunkHierarchy = Field(default_factory=ChunkHierarchy)

    @property
    def is_leaf(self) -> bool:
        return not self.hierarchy.child_ids

    @property
    def embedding_text(self) -> str:
        """Include parent headings in retrieval without changing the source text."""
        if self.metadata.header_path == "/":
            return self.content
        return f"{self.metadata.header_path}\n\n{self.content}"


class Chunk(BaseModel):
    """A chunk of text from a document with embedding."""

    id: UUID = Field(default_factory=uuid4, description="Unique chunk identifier")
    document_id: UUID = Field(description="Parent document identifier")
    content: str = Field(description="Chunk text; the title for an image or a sound")
    media_type: MediaType = MediaType.TEXT
    embedding: list[float] | None = Field(
        default=None, description="Leaf vector; parent contexts have no embedding"
    )
    chunk_index: int = Field(description="Sequence position in document")
    metadata: ChunkMetadata = Field(default_factory=ChunkMetadata)
    hierarchy: ChunkHierarchy = Field(default_factory=ChunkHierarchy)
    created_at: datetime = Field(default_factory=naive_utcnow)

    @property
    def is_leaf(self) -> bool:
        return not self.hierarchy.child_ids


class Document(BaseModel):
    """A document, how it was indexed, and its chunks."""

    id: UUID = Field(default_factory=uuid4, description="Unique document identifier")
    title: str = Field(description="Document title")
    uri: str = Field(description="Original document URI/path")
    mime_type: str = Field(description="MIME type (application/pdf, etc.)")
    content_hash: str = Field(description="SHA256 hash of original content")
    domain: Domain | None = Field(
        default=None, description="Subject of the document, such as gr20 or python-ia"
    )
    status: DocumentStatus = Field(default=DocumentStatus.PENDING)
    chunk_count: int = Field(default=0, description="Number of chunks created")
    leaf_count: int = Field(default=0, description="Number of searchable chunks")
    embedding_model: str | None = Field(
        default=None, description="Model of the vectors; the oldest documents name none"
    )
    embedding_document_prefix: str | None = None
    chunk_size: int | None = Field(
        default=None, description="How the text was cut; None when unknown or a media"
    )
    chunk_overlap: int | None = None
    chunker_version: int | None = None
    storage_key: str | None = Field(
        default=None, description="Where the original file is stored"
    )
    created_at: datetime = Field(default_factory=naive_utcnow)
    updated_at: datetime = Field(default_factory=naive_utcnow)
    chunks: list[Chunk] = Field(
        default_factory=list, description="Nested chunks (optional)"
    )


class SearchHit(BaseModel):
    """A search result hit from vector similarity search."""

    document_id: UUID = Field(description="Document identifier")
    chunk_id: UUID = Field(description="Chunk identifier")
    chunk_content: str = Field(description="Chunk text")
    media_type: MediaType = MediaType.TEXT
    similarity_score: float = Field(description="Cosine similarity score [-1, 1]")
    document_title: str = Field(description="Document title for context")
    domain: str | None = None
    chunk_index: int = Field(description="Chunk sequence position")
    metadata: ChunkMetadata = Field(default_factory=ChunkMetadata)
    hierarchy: ChunkHierarchy = Field(default_factory=ChunkHierarchy)
    matched_chunk_ids: list[UUID] = Field(default_factory=list)
    score_type: Literal["cosine", "max_leaf_cosine"] = "cosine"


class SearchParameters(BaseModel):
    """Parameters for a RAG search query."""

    # A misspelt option must not be ignored: the search would answer without it.
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, description="Search query text")
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=100,
        description="Number of results to return; RAG_TOP_K by default",
    )
    similarity_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum cosine similarity (0.0 = no filter); "
        "RAG_SIMILARITY_THRESHOLD by default",
    )
    media_type: MediaType | None = Field(
        default=None,
        description="Optional media type filter",
    )
    domain: Domain | None = Field(
        default=None,
        description="Search the documents of this domain only; all of them by default",
    )
    hierarchical: bool = Field(
        default=True,
        description=(
            "Merge matching siblings into their parent context when a majority matches"
        ),
    )
    embedding_dimensions: int | None = Field(
        default=None,
        ge=128,
        le=RagSettings.EMBEDDING_DIMENSIONS,
        description=(
            "MRL prefix dimension used for this search; defaults to the full "
            "stored embedding dimension"
        ),
    )

    @property
    def compared_dimensions(self) -> int:
        """How many dimensions of the stored vectors this search compares."""
        return self.embedding_dimensions or RagSettings.EMBEDDING_DIMENSIONS

    @field_validator("query")
    @classmethod
    def validate_query(cls, query: str) -> str:
        """Reject whitespace-only questions before running the embedding model."""
        query = query.strip()
        if not query:
            raise ValueError("Search query must not be blank")
        return query


class IndexationOutcome(str, Enum):
    """What indexing a content did to the documents."""

    CREATED = "created"
    # The chunks and vectors of a known document were made again.
    REBUILT = "rebuilt"
    # They were kept; only its title or its domain can have changed.
    REUSED = "reused"


class IndexationResult(BaseModel):
    """Result of document indexation operation."""

    document: Document = Field(description="Indexed document")
    outcome: IndexationOutcome
    chunk_count: int = Field(description="Number of chunks created")
    embedding_time_ms: float = Field(
        default=0.0, description="Time spent on embeddings"
    )


class ReindexStatus(str, Enum):
    """What reindexing did to one document."""

    REINDEXED = "reindexed"
    UP_TO_DATE = "up_to_date"
    FAILED = "failed"


class ReindexOutcome(BaseModel):
    """The result of reindexing one document among all of them."""

    document_id: UUID
    status: ReindexStatus
    error_code: str | None = None
    message: str | None = None
