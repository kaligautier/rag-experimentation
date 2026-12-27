"""The list tool gives the agent titles only, however many documents there are."""

from contextlib import asynccontextmanager

import pytest
from google.adk.tools import FunctionTool

from app import dependencies
from app.components.tools.custom.list_documents import list_documents
from app.services.rag.models import Document
from test.unit.fakes import fake_unit_of_work


@pytest.fixture
def uow(monkeypatch):
    uow = fake_unit_of_work()

    @asynccontextmanager
    async def open_unit_of_work():
        yield uow

    monkeypatch.setattr(dependencies, "open_unit_of_work", open_unit_of_work)
    return uow


def document(title):
    return Document(
        title=title, uri=title, mime_type="text/markdown", content_hash=title
    )


async def should_return_the_titles_and_the_number_of_documents(uow, mock_tool_context):
    uow.rag.list_documents.return_value = (
        [document("Prompting avancé"), document("GR20 Randonnée")],
        340,
    )

    tool = FunctionTool(list_documents)
    result = await tool.run_async(args={}, tool_context=mock_tool_context)

    assert result == {
        "status": "success",
        "total": 340,
        "documents": ["Prompting avancé", "GR20 Randonnée"],
    }
    uow.rag.list_documents.assert_awaited_once_with(100, domain=None)


async def should_list_the_domain_of_the_session_only(uow, mock_tool_context):
    mock_tool_context.state["domain"] = "gr20"
    uow.rag.list_documents.return_value = ([document("GR20 Randonnée")], 1)

    tool = FunctionTool(list_documents)
    await tool.run_async(args={}, tool_context=mock_tool_context)

    uow.rag.list_documents.assert_awaited_once_with(100, domain="gr20")


async def should_say_that_nothing_is_indexed(uow):
    uow.rag.list_documents.return_value = ([], 0)

    assert await list_documents() == {"status": "success", "total": 0, "documents": []}


async def should_return_a_failure_the_agent_can_read(uow):
    uow.rag.list_documents.side_effect = RuntimeError("secret connection string")

    result = await list_documents()

    assert (result["status"], result["error_code"]) == ("error", "GENERIC_ERROR")
    assert "secret" not in str(result)


def should_ask_the_model_for_no_argument():
    declaration = FunctionTool(list_documents)._get_declaration()

    schema = declaration.parameters_json_schema or {}
    assert not schema.get("properties")
