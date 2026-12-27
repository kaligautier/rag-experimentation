"""REST API routes for RAG (Retrieval-Augmented Generation).

Error handling: the services and their adapters raise typed ``AppError`` subclasses
and the application-level exception handlers translate them to HTTP responses.
Leaving a request rolls back what its service did not commit, so no per-route
``try/except`` is needed.
"""

from typing import Annotated, TypedDict
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile

from app.config.settings import settings
from app.dependencies import (
    get_indexation_service,
    get_interrogation_service,
    get_rag_repository,
    get_reindexation_service,
)
from app.models.rag import (
    DeletionResponse,
    DocumentDetail,
    DocumentListResponse,
    DocumentResponse,
    DocumentSummary,
    DomainListResponse,
    DomainSummary,
    IndexResponse,
    ReindexResponse,
    SearchResponse,
)
from app.ports.rag import RagRepositoryPort
from app.routes.upload_limit import BoundedUploadRoute
from app.services.rag.document_source import is_markdown, validate_filename
from app.services.rag.indexation_service import IndexationService
from app.services.rag.interrogation_service import InterrogationService
from app.services.rag.media import get_media_format
from app.services.rag.models import Domain, SearchParameters
from app.services.rag.reindexation_service import ReindexationService
from app.utils.error import UnsupportedDocumentError

router = APIRouter(prefix="/rag", tags=["rag"])

Indexation = Annotated[IndexationService, Depends(get_indexation_service)]
Reindexation = Annotated[ReindexationService, Depends(get_reindexation_service)]
Interrogation = Annotated[InterrogationService, Depends(get_interrogation_service)]
Repository = Annotated[RagRepositoryPort, Depends(get_rag_repository)]


class _Upload(TypedDict):
    content: bytes
    uri: str
    mime_type: str
    filename: str


async def _read_upload(file: UploadFile) -> _Upload:
    """Refuse a name or a format that cannot be indexed, then read the file."""
    filename = validate_filename(file.filename or "")
    media = get_media_format(filename)
    if media is None and not is_markdown(filename):
        raise UnsupportedDocumentError(details={"filename": file.filename})
    return {
        # One byte above the limit is enough for the service to refuse the file.
        "content": await file.read(settings.rag.MAX_UPLOAD_BYTES + 1),
        "uri": filename,
        "mime_type": "text/markdown" if media is None else media.mime_type,
        "filename": filename,
    }


async def index_document(
    service: Indexation,
    file: Annotated[UploadFile, File()],
    title: Annotated[str, Form(max_length=500)],
    force: Annotated[bool, Form()] = False,
    domain: Annotated[Domain | None, Form()] = None,
) -> IndexResponse:
    """Index a Markdown document, an image or a voice note into the RAG system."""
    upload = await _read_upload(file)
    result = await service.index_document(
        **upload, title=title or upload["filename"], force=force, domain=domain
    )
    return IndexResponse.of(result)


async def replace_document(
    document_id: UUID,
    service: Indexation,
    file: Annotated[UploadFile, File()],
    title: Annotated[str, Form(max_length=500)] = "",
) -> IndexResponse:
    """Replace the content of a document; its title stays unless a new one is sent."""
    result = await service.replace_document(
        document_id, **await _read_upload(file), title=title
    )
    return IndexResponse.of(result)


router.add_api_route(
    "/index", index_document, methods=["POST"], route_class_override=BoundedUploadRoute
)
router.add_api_route(
    "/documents/{document_id}",
    replace_document,
    methods=["PUT"],
    route_class_override=BoundedUploadRoute,
)


@router.post("/documents/{document_id}/reindex")
async def reindex_document(document_id: UUID, service: Reindexation) -> IndexResponse:
    """Rebuild the chunks and vectors of a document from its stored original."""
    return IndexResponse.of(await service.reindex_document(document_id))


@router.post("/reindex")
async def reindex_stale_documents(service: Reindexation) -> ReindexResponse:
    """Rebuild every document that was indexed with other settings."""
    return ReindexResponse(documents=await service.reindex_stale_documents())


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
    domain: Annotated[Domain | None, Query()] = None,
) -> DocumentListResponse:
    """List indexed documents."""
    documents, total = await repository.list_documents(limit, offset, domain)
    return DocumentListResponse(
        total=total,
        limit=limit,
        offset=offset,
        documents=[DocumentSummary.model_validate(document) for document in documents],
    )


@router.get("/domains")
async def list_domains(repository: Repository) -> DomainListResponse:
    """List the domains, and how many documents and chunks each one holds."""
    return DomainListResponse(
        domains=[
            DomainSummary.model_validate(domain)
            for domain in await repository.list_domains()
        ]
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
