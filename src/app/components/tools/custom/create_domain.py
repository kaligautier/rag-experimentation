"""Tool for creating a domain of the RAG system."""

import logging

from google.adk.tools import ToolContext

from app.components.tools.custom._errors import tool_error_result
from app.components.tools.custom._session import domain_name, session_domain
from app.dependencies import open_domain_service

logger = logging.getLogger(__name__)


async def create_domain(name: str, tool_context: ToolContext | None = None) -> dict:
    """Create an empty domain. Call it only when the user asks for a new domain.

    Args:
        name: Letters, digits and hyphens, such as python-ia
        tool_context: ADK tool context

    Returns:
        The name of the domain, and where the documents of this conversation go
    """
    try:
        name = domain_name(name)
        current = session_domain(tool_context)
        async with open_domain_service() as service:
            domain = await service.create_domain(name)
    except Exception as e:
        return tool_error_result(e, "Domain creation", logger)
    # Without this, a model could say that the next document goes into the new domain.
    if current == domain.name:
        place = "The documents indexed in this conversation go into it"
    else:
        used = f"the domain '{current}'" if current else "no domain"
        place = (
            f"This conversation still uses {used}: its documents do not go into the "
            "new one until the user changes the domain in the session's state"
        )
    return {
        "status": "success",
        "name": domain.name,
        "message": f"Created the empty domain '{domain.name}'. {place}",
    }
