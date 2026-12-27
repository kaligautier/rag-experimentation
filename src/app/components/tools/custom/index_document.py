"""Tool for indexing documents into the RAG system."""

import logging

from google.adk.tools import ToolContext

from app.components.tools.custom._errors import tool_error_result
from app.components.tools.custom._session import session_domain
from app.dependencies import open_indexation_service

logger = logging.getLogger(__name__)


async def index_document(
    title: str,
    content: str,
    mime_type: str = "text/plain",
    uri: str = "",
    tool_context: ToolContext | None = None,
) -> dict:
    """Index a document into the RAG system.

    Args:
        title: Plain Markdown filename ending in .md or .markdown, used as the title
        content: Markdown document text, encoded as UTF-8 before indexing
        mime_type: MIME type of the document
        uri: Optional document URI/path
        tool_context: ADK tool context

    Returns:
        Result with document ID, chunk count, and status
    """
    try:
        domain = session_domain(tool_context)
        async with open_indexation_service() as service:
            result = await service.index_document(
                content=content.encode("utf-8"),
                title=title,
                uri=uri,
                mime_type=mime_type,
                filename=title,
                domain=domain,
            )
    except Exception as e:
        return tool_error_result(e, "Document indexation", logger)
    stored = result.document.domain
    place = f"in the domain '{stored}'" if stored else "in no domain"
    if result.created:
        message = f"Indexed {result.chunk_count} chunks from '{title}', {place}"
    elif result.embedding_time_ms:
        message = f"Indexed '{title}' again: {result.chunk_count} chunks, {place}"
    elif domain:
        message = f"The content of '{title}' was already indexed; it is in '{domain}'"
    else:
        message = f"The content of '{title}' was already indexed; nothing changed"
    return {
        "status": "success",
        "document_id": str(result.document.id),
        "title": result.document.title,
        "chunk_count": result.chunk_count,
        "message": message,
    }
