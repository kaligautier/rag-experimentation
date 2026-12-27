"""What the RAG API answers, and the shorter results of the agent's tools."""

from datetime import UTC, datetime
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from app.services.rag.models import (
    ChunkHierarchy,
    ChunkMetadata,
    Document,
    Domain,
    DomainKeywords,
    IndexationOutcome,
    IndexationResult,
    MediaType,
    ReindexOutcome,
    SearchHit,
    SearchParameters,
)


class _View(BaseModel):
    """Reads its fields from the domain object of the same name."""

    model_config = ConfigDict(from_attributes=True)


def _as_utc(value: datetime) -> datetime:
    """Name the time zone of a stored date, which a browser would take for local."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


class _Success(BaseModel):
    status: Literal["success"] = "success"


class SearchResult(_View):
    document_id: UUID
    document_title: str
    domain: str | None
    chunk_id: UUID
    chunk_index: int
    similarity_score: Annotated[float, AfterValidator(lambda score: round(score, 3))]
    content: str = Field(validation_alias="chunk_content")
    media_type: MediaType
    metadata: ChunkMetadata
    hierarchy: ChunkHierarchy
    matched_chunk_ids: list[UUID]
    score_type: str


class SearchResponse(_Success):
    query: str
    embedding_dimensions: int
    result_count: int
    results: list[SearchResult]

    @classmethod
    def of(cls, parameters: SearchParameters, hits: list[SearchHit]) -> Self:
        return cls(
            query=parameters.query,
            embedding_dimensions=parameters.compared_dimensions,
            result_count=len(hits),
            results=[SearchResult.model_validate(hit) for hit in hits],
        )


class AgentPassage(BaseModel):
    """What the agent needs to answer and to name its source.

    Identifiers and scores stay out: they would fill most of a small model's context.
    """

    document: str
    section: str | None
    content: str

    @classmethod
    def of(cls, hit: SearchHit) -> Self:
        return cls(
            document=hit.document_title,
            section=_section_path(hit.metadata),
            content=hit.chunk_content,
        )


def _section_path(metadata: ChunkMetadata) -> str | None:
    """The titles above the section, then its own: ``/GR20/Refuges``.

    The stored path is never split: a title such as "CI/CD" holds a slash itself.
    """
    separator = "" if metadata.header_path.endswith("/") else "/"
    path = f"{metadata.header_path}{separator}{metadata.section_title or ''}"
    return None if path == "/" else path


class AgentSearchResponse(_Success):
    result_count: int
    results: list[AgentPassage]

    @classmethod
    def of(cls, hits: list[SearchHit]) -> Self:
        return cls(
            result_count=len(hits), results=[AgentPassage.of(hit) for hit in hits]
        )


class AgentDomainTitles(BaseModel):
    domain: str | None
    documents: list[str]


class AgentDocumentList(_Success):
    """Titles alone, to spare a small model's context, and each domain named once.

    ``total`` counts every document, even when only some are listed. ``limited_to`` is
    the only domain listed, or None for all of them.
    """

    total: int
    limited_to: str | None
    domains: list[AgentDomainTitles]

    @classmethod
    def of(cls, documents: list[Document], total: int, domain: str | None) -> Self:
        titles: dict[str | None, list[str]] = {}
        for document in documents:
            titles.setdefault(document.domain, []).append(document.title)
        return cls(
            total=total,
            limited_to=domain,
            domains=[
                AgentDomainTitles(domain=name, documents=listed)
                for name, listed in titles.items()
            ],
        )


class AgentDomain(_View):
    name: str
    document_count: int


class AgentDomainList(_Success):
    domains: list[AgentDomain]


class IndexResponse(_Success):
    created: bool
    document_id: UUID
    title: str
    domain: str | None
    chunk_count: int
    leaf_count: int
    embedding_time_ms: float

    @classmethod
    def of(cls, result: IndexationResult) -> Self:
        return cls(
            created=result.outcome is IndexationOutcome.CREATED,
            document_id=result.document.id,
            title=result.document.title,
            domain=result.document.domain,
            chunk_count=result.chunk_count,
            leaf_count=result.document.leaf_count,
            embedding_time_ms=result.embedding_time_ms,
        )


class DocumentSummary(_View):
    id: UUID
    title: str
    uri: str
    domain: str | None
    chunk_count: int
    leaf_count: int
    created_at: Annotated[datetime, AfterValidator(_as_utc)]


class DocumentListResponse(_Success):
    total: int
    limit: int
    offset: int
    documents: list[DocumentSummary]


class ChunkDetail(_View):
    index: int = Field(validation_alias="chunk_index")
    id: UUID
    content: str
    media_type: MediaType
    metadata: ChunkMetadata
    is_leaf: bool
    hierarchy: ChunkHierarchy


class DocumentDetail(DocumentSummary):
    chunks: list[ChunkDetail]


class DocumentResponse(_Success):
    document: DocumentDetail


_KEYWORDS = (
    "One to three keywords about the domain, such as: randonnée, montagne, Corse. "
    "The model that chooses the domain of a question reads them"
)


class _Request(BaseModel):
    """Refuses a misspelt field, which would be ignored without a word."""

    model_config = ConfigDict(extra="forbid")


class DomainRequest(_Request):
    name: Domain = Field(
        description="Letters, digits and hyphens, such as python-ia; ood and "
        "hors-sujet are reserved"
    )
    keywords: DomainKeywords | None = Field(default=None, description=_KEYWORDS)


class DomainDescription(_Request):
    # Required: a request that misspells the field must not erase the keywords.
    keywords: DomainKeywords | None = Field(
        description=f"{_KEYWORDS}. Send null to remove them"
    )


class DomainSummary(_View):
    name: str
    keywords: str | None
    document_count: int
    chunk_count: int
    created_at: Annotated[datetime, AfterValidator(_as_utc)]


class DomainResponse(_Success):
    domain: DomainSummary


class DomainListResponse(_Success):
    domains: list[DomainSummary]


class DeletionResponse(_Success):
    message: str


class ReindexResponse(_Success):
    documents: list[ReindexOutcome]
