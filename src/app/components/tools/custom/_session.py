"""The domain that the tools use; the agent's model can only narrow a list to one."""

from google.adk.tools import ToolContext
from pydantic import TypeAdapter, ValidationError

from app.services.rag.models import NOT_COVERED, OUT_OF_DOMAIN, Domain
from app.utils.error import InvalidInputError
from app.utils.tool_message import ToolMessage

# Set by hand, for the whole conversation.
DOMAIN_KEY = "domain"
# Written by DomainRouterPlugin, for one question: ADK forgets a "temp:" key at the end
# of the run, so that a guess never becomes the domain of the conversation. It holds
# NOT_COVERED when the model is sure that the question belongs to no domain, and
# OUT_OF_DOMAIN when it is not sure enough of its answer.
ROUTED_DOMAIN_KEY = "temp:domain"

_DOMAIN = TypeAdapter(Domain)


def session_domain(tool_context: ToolContext | None) -> str | None:
    """The only domain this conversation can use, or None for all the documents.

    It is the ``domain`` of the ADK session's state. The model neither chooses it nor
    sees it: a wrong choice would hide the answer without any error.
    """
    value = tool_context.state.get(DOMAIN_KEY) if tool_context else None
    if not value:
        return None
    return domain_name(value, ToolMessage.INVALID_SESSION_DOMAIN)


def listed_domain(asked: str | None, tool_context: ToolContext | None) -> str | None:
    """The domain to list: the one the user asked for, else the conversation's.

    A conversation limited to a domain cannot list another one: it is refused, because
    the documents of the wrong domain would pass for the answer.
    """
    current = session_domain(tool_context)
    if not asked:
        return current
    domain = domain_name(asked)
    if current and domain != current:
        raise InvalidInputError(
            ToolMessage.LIMITED_TO_ANOTHER_DOMAIN.format(
                domain=domain, current=current
            ),
            details={"field": "domain"},
        )
    return domain


def take_routed_domain(tool_context: ToolContext | None) -> str | None:
    """The domain that a model chose for this question, or None for all the documents.

    It is given to one search only: the agent searches again when the passages do not
    hold the answer. The choice may then be wrong, so that search covers every document.
    The other tools never use it: a wrong one must not decide where to store a document.
    """
    domain = tool_context.state.get(ROUTED_DOMAIN_KEY) if tool_context else None
    if tool_context and domain:
        tool_context.state[ROUTED_DOMAIN_KEY] = None
    # The model does not know the documents: they may still hold the answer.
    return None if domain in (NOT_COVERED, OUT_OF_DOMAIN) else domain


def domain_name(value: object, message: str = ToolMessage.INVALID_DOMAIN) -> str:
    """The name as it is stored, or an error that says how to write one."""
    try:
        return _DOMAIN.validate_python(value)
    except ValidationError as error:
        raise InvalidInputError(message, details={"field": "domain"}) from error
