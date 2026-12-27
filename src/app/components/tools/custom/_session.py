"""The domain that the tools use, which the agent's model cannot change."""

from google.adk.tools import ToolContext
from pydantic import TypeAdapter, ValidationError

from app.services.rag.models import Domain
from app.utils.error import InvalidInputError
from app.utils.tool_message import ToolMessage

# Written by DomainRouterPlugin. ADK forgets a "temp:" key at the end of the run: the
# domain of a question never becomes the one of the conversation.
ROUTED_DOMAIN_KEY = "temp:domain"

_DOMAIN = TypeAdapter(Domain)


def session_domain(tool_context: ToolContext | None) -> str | None:
    """The only domain this conversation can use, or None for all the documents.

    It is the ``domain`` of the ADK session's state. The model neither chooses it nor
    sees it: a wrong choice would hide the answer without any error.
    """
    value = tool_context.state.get("domain") if tool_context else None
    if not value:
        return None
    return domain_name(value, ToolMessage.INVALID_SESSION_DOMAIN)


def searched_domain(tool_context: ToolContext | None) -> str | None:
    """Return the domain to search: the session's one, or the one of this question.

    Only a search uses the second one: a wrong guess must not store a document in the
    wrong domain, nor hide some from the list.
    """
    domain = session_domain(tool_context)
    if domain is None and tool_context:
        return tool_context.state.get(ROUTED_DOMAIN_KEY)
    return domain


def domain_name(value: object, message: str = ToolMessage.INVALID_DOMAIN) -> str:
    """The name as it is stored, or an error that says how to write one."""
    try:
        return _DOMAIN.validate_python(value)
    except ValidationError as error:
        raise InvalidInputError(message, details={"field": "domain"}) from error
