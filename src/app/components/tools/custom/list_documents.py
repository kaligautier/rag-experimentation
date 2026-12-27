"""Tool for listing the documents of the RAG system."""

import logging

from google.adk.tools import ToolContext

from app.components.tools.custom._errors import tool_error_result
from app.components.tools.custom._session import listed_domain
from app.dependencies import open_rag_repository
from app.models.rag import AgentDocumentList
from app.utils.tool_message import ToolAction

logger = logging.getLogger(__name__)

# A hundred titles take about a fifth of the context of a small model.
MAX_LISTED_DOCUMENTS = 100


async def list_documents(
    domain: str | None = None, tool_context: ToolContext | None = None
) -> dict:
    """List the indexed documents. Call it when the user asks which documents there are.

    Args:
        domain: Name of a domain, such as python-ia, only when the user asks for the
            documents of one; leave it out for all of them
        tool_context: ADK tool context

    Returns:
        The total number of documents and, for each domain, the titles of its
        documents, the 100 newest at most; limited_to names the only domain listed
    """
    try:
        domain = listed_domain(domain, tool_context)
        async with open_rag_repository() as repository:
            documents, total = await repository.list_documents(
                MAX_LISTED_DOCUMENTS, domain=domain
            )
        return AgentDocumentList.of(documents, total, domain).model_dump(mode="json")
    except Exception as e:
        return tool_error_result(e, ToolAction.LIST_DOCUMENTS, logger)
