"""Tool for listing the domains of the RAG system."""

import logging

from app.components.tools.custom._errors import tool_error_result
from app.dependencies import open_rag_repository
from app.models.rag import AgentDomain, AgentDomainList
from app.utils.tool_message import ToolAction

logger = logging.getLogger(__name__)


async def list_domains() -> dict:
    """List the domains, the subjects that group the documents.

    Call it when the user asks which domains there are.

    Returns:
        The name of each domain and its number of documents
    """
    try:
        async with open_rag_repository() as repository:
            domains = await repository.list_domains()
        return AgentDomainList(
            domains=[AgentDomain.model_validate(domain) for domain in domains]
        ).model_dump(mode="json")
    except Exception as e:
        return tool_error_result(e, ToolAction.LIST_DOMAINS, logger)
