"""Error payloads returned by ADK tools."""

import logging

import pytest

from app.components.tools.custom._errors import tool_error_result
from app.utils.error import DocumentLimitError
from app.utils.tool_message import ToolAction, ToolMessage

logger = logging.getLogger("test.tools")


def should_expose_code_and_message_for_typed_errors():
    error = DocumentLimitError("Document exceeds 10 bytes", details={"limit": 10})

    result = tool_error_result(error, ToolAction.INDEX_DOCUMENT, logger)

    assert result == {
        "status": "error",
        "error_code": "DOCUMENT_TOO_LARGE",
        "error": "Document exceeds 10 bytes",
        "details": {"limit": 10},
        "message": "Document indexation failed: Document exceeds 10 bytes",
    }


def should_hide_unexpected_exception_text():
    result = tool_error_result(
        RuntimeError("dsn=postgres://u:p@h"), ToolAction.SEARCH_DOCUMENTS, logger
    )

    assert result["status"] == "error"
    assert result["error_code"] == "GENERIC_ERROR"
    assert "postgres" not in str(result)


@pytest.mark.parametrize("message", ToolMessage)
def should_only_hold_templates_that_the_tools_can_fill(message):
    values = dict.fromkeys(
        ("action", "reason", "title", "chunk_count", "domain", "current"), "x"
    )

    assert "{" not in message.format(**values)
