"""What the RAG API answers; the agent's search tool returns the same results."""

from datetime import datetime
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from app.services.rag.models import (
    ChunkHierarchy,
    ChunkMetadata,
    IndexationResult,
    MediaType,
    ReindexOutcome,
    SearchHit,
    SearchParameters,
)


class _View(BaseModel):
    """Reads its fields from the domain object of the same name."""

    model_config = ConfigDict(from_attributes=True)


class _Success(BaseModel):
    status: Literal["success"] = "success"


class SearchResult(_View):
    document_id: UUID
    document_title: str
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


class IndexResponse(_Success):
    created: bool
    document_id: UUID
    title: str
    chunk_count: int
    leaf_count: int
    embedding_time_ms: float

    @classmethod
    def of(cls, result: IndexationResult) -> Self:
        return cls(
            created=result.created,
            document_id=result.document.id,
            title=result.document.title,
            chunk_count=result.chunk_count,
            leaf_count=result.document.leaf_count,
            embedding_time_ms=result.embedding_time_ms,
        )


class DocumentSummary(_View):
    id: UUID
    title: str
    uri: str
    chunk_count: int
    leaf_count: int
    created_at: datetime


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


class DeletionResponse(_Success):
    message: str


class ReindexResponse(_Success):
    documents: list[ReindexOutcome]
