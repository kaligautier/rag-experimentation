"""REST API routes for RAG (Retrieval-Augmented Generation).

Error handling: the services and their adapters raise typed ``AppError`` subclasses
and the application-level exception handlers translate them to HTTP responses.
Leaving a request rolls back what its service did not commit, so no per-route
``try/except`` is needed.
"""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile

from app.config.settings import settings
from app.dependencies import (
    get_indexation_service,
    get_interrogation_service,
    get_rag_repository,
)
from app.models.rag import (
    DeletionResponse,
    DocumentDetail,
    DocumentListResponse,
    DocumentResponse,
    DocumentSummary,
    IndexResponse,
    SearchResponse,
)
from app.ports.rag import RagRepositoryPort
from app.routes.upload_limit import BoundedUploadRoute
from app.services.rag.document_source import is_markdown, validate_filename
from app.services.rag.indexation_service import IndexationService
from app.services.rag.interrogation_service import InterrogationService
from app.services.rag.media import get_media_format
from app.services.rag.models import SearchParameters
from app.utils.error import UnsupportedDocumentError

router = APIRouter(prefix="/rag", tags=["rag"])

Indexation = Annotated[IndexationService, Depends(get_indexation_service)]
Interrogation = Annotated[InterrogationService, Depends(get_interrogation_service)]
Repository = Annotated[RagRepositoryPort, Depends(get_rag_repository)]


async def index_document(
    service: Indexation,
    file: Annotated[UploadFile, File()],
    title: Annotated[str, Form(max_length=500)],
    force: Annotated[bool, Form()] = False,
) -> IndexResponse:
    """Index a Markdown document, an image or a voice note into the RAG system."""
    filename = validate_filename(file.filename or "")
    media = get_media_format(filename)
    if media is None and not is_markdown(filename):
        raise UnsupportedDocumentError(details={"filename": file.filename})

    result = await service.index_document(
        # One byte above the limit is enough for the service to refuse the file.
        content=await file.read(settings.rag.MAX_UPLOAD_BYTES + 1),
        title=title or filename,
        uri=filename,
        mime_type="text/markdown" if media is None else media.mime_type,
        filename=filename,
        force=force,
    )
    return IndexResponse.of(result)


router.add_api_route(
    "/index", index_document, methods=["POST"], route_class_override=BoundedUploadRoute
)


@router.post("/search")
async def search_documents(
    params: SearchParameters, service: Interrogation
) -> SearchResponse:
    """Search documents using vector similarity."""
    return SearchResponse.of(params, await service.search(params))


@router.get("/documents")
async def list_documents(
    repository: Repository,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListResponse:
    """List indexed documents."""
    documents, total = await repository.list_documents(limit, offset)
    return DocumentListResponse(
        total=total,
        limit=limit,
        offset=offset,
        documents=[DocumentSummary.model_validate(document) for document in documents],
    )


@router.get("/documents/{document_id}")
async def get_document(document_id: UUID, repository: Repository) -> DocumentResponse:
    """Get document details with chunks."""
    document = await repository.get_document(document_id)
    return DocumentResponse(document=DocumentDetail.model_validate(document))


@router.delete("/documents/{document_id}")
async def delete_document(document_id: UUID, service: Indexation) -> DeletionResponse:
    """Delete a document."""
    await service.delete_document(document_id)
    return DeletionResponse(message=f"Document {document_id} deleted")
