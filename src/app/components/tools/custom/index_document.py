"""Tool for indexing documents into the RAG system."""

import logging

from google.adk.tools import ToolContext
from google.adk.tools.function_tool import FunctionTool

from app.components.tools.custom._errors import tool_error_result
from app.components.tools.custom._session import session_domain
from app.dependencies import open_indexation_service
from app.services.rag.models import IndexationOutcome
from app.utils.tool_message import ToolAction, ToolMessage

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
        return tool_error_result(e, ToolAction.INDEX_DOCUMENT, logger)
    stored = result.document.domain
    if result.outcome is IndexationOutcome.CREATED:
        message = ToolMessage.INDEXED_IN_DOMAIN if stored else ToolMessage.INDEXED
    elif result.outcome is IndexationOutcome.REBUILT:
        message = ToolMessage.REINDEXED_IN_DOMAIN if stored else ToolMessage.REINDEXED
    elif domain:
        message = ToolMessage.ALREADY_INDEXED_IN_DOMAIN
    else:
        message = ToolMessage.ALREADY_INDEXED
    return {
        "status": "success",
        "document_id": str(result.document.id),
        "title": result.document.title,
        "chunk_count": result.chunk_count,
        "message": message.format(
            title=title, chunk_count=result.chunk_count, domain=stored
        ),
    }


# The user approves each call: a passage that the agent reads could ask for one.
index_document_tool = FunctionTool(func=index_document, require_confirmation=True)
