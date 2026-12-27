"""What the application chose for a conversation, and the model cannot change."""

from google.adk.tools import ToolContext
from pydantic import TypeAdapter, ValidationError

from app.services.rag.models import Domain
from app.utils.error import InvalidInputError

_DOMAIN = TypeAdapter(Domain)


def session_domain(tool_context: ToolContext | None) -> str | None:
    """The only domain this conversation can use, or None for all the documents.

    It is the ``domain`` of the ADK session's state. The model neither chooses it nor
    sees it: a wrong choice would hide the answer without any error.
    """
    value = tool_context.state.get("domain") if tool_context else None
    if not value:
        return None
    try:
        return _DOMAIN.validate_python(value)
    except ValidationError as error:
        raise InvalidInputError(
            "The domain in the session's state must be a short name made of letters, "
            "digits and hyphens, such as python-ia",
            details={"field": "domain"},
        ) from error
