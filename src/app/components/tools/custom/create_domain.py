"""Tool for creating a domain of the RAG system."""

import logging

from google.adk.tools import ToolContext
from google.adk.tools.function_tool import FunctionTool

from app.components.tools.custom._errors import tool_error_result
from app.components.tools.custom._session import domain_name, session_domain
from app.dependencies import open_domain_service
from app.utils.tool_message import ToolAction, ToolMessage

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
        return tool_error_result(e, ToolAction.CREATE_DOMAIN, logger)
    if current == domain.name:
        message = ToolMessage.DOMAIN_CREATED_AND_USED
    elif current:
        message = ToolMessage.DOMAIN_CREATED_BESIDE_CURRENT
    else:
        message = ToolMessage.DOMAIN_CREATED
    return {
        "status": "success",
        "name": domain.name,
        "message": message.format(domain=domain.name, current=current),
    }


# The user approves each call: a passage that the agent reads could ask for one.
create_domain_tool = FunctionTool(func=create_domain, require_confirmation=True)
