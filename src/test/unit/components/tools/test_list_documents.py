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


def document(title, domain=None):
    return Document(
        title=title,
        uri=title,
        mime_type="text/markdown",
        content_hash=title,
        domain=domain,
    )


async def should_return_the_titles_by_domain_and_the_number_of_documents(
    uow, mock_tool_context
):
    uow.rag.list_documents.return_value = (
        [
            document("Prompting avancé", "python-ia"),
            document("GR20 Randonnée", "gr20"),
            document("LiteLLM", "python-ia"),
            document("Notes"),
        ],
        340,
    )

    tool = FunctionTool(list_documents)
    result = await tool.run_async(args={}, tool_context=mock_tool_context)

    assert result == {
        "status": "success",
        "total": 340,
        "limited_to": None,
        "domains": [
            {"domain": "python-ia", "documents": ["Prompting avancé", "LiteLLM"]},
            {"domain": "gr20", "documents": ["GR20 Randonnée"]},
            {"domain": None, "documents": ["Notes"]},
        ],
    }
    uow.rag.list_documents.assert_awaited_once_with(100, domain=None)


@pytest.mark.parametrize(
    ("current", "asked", "listed"),
    [
        (None, None, None),
        (None, "", None),
        (None, "Python-IA", "python-ia"),
        ("gr20", None, "gr20"),
        ("gr20", "GR20", "gr20"),
    ],
)
async def should_list_the_domain_asked_for_or_the_one_of_the_session(
    uow, mock_tool_context, current, asked, listed
):
    mock_tool_context.state["domain"] = current
    # What the router chose is a guess for the search: it must not hide documents here.
    mock_tool_context.state["temp:domain"] = "eval"
    uow.rag.list_documents.return_value = ([], 0)

    result = await list_documents(asked, mock_tool_context)

    uow.rag.list_documents.assert_awaited_once_with(100, domain=listed)
    assert result["limited_to"] == listed
    assert mock_tool_context.state["temp:domain"] == "eval"


async def should_refuse_to_leave_the_domain_of_the_session(uow, mock_tool_context):
    mock_tool_context.state["domain"] = "gr20"

    result = await list_documents("python-ia", mock_tool_context)

    assert (result["status"], result["error_code"]) == ("error", "INVALID_INPUT")
    assert "limited to the domain 'gr20'" in result["error"]
    uow.rag.list_documents.assert_not_awaited()


async def should_say_how_to_write_the_domain(uow, mock_tool_context):
    result = await list_documents("python ia", mock_tool_context)

    assert "letters, digits and hyphens" in result["error"]
    uow.rag.list_documents.assert_not_awaited()


async def should_say_that_nothing_is_indexed(uow):
    uow.rag.list_documents.return_value = ([], 0)

    assert await list_documents() == {
        "status": "success",
        "total": 0,
        "limited_to": None,
        "domains": [],
    }


async def should_return_a_failure_the_agent_can_read(uow):
    uow.rag.list_documents.side_effect = RuntimeError("secret connection string")

    result = await list_documents()

    assert (result["status"], result["error_code"]) == ("error", "GENERIC_ERROR")
    assert "secret" not in str(result)


def should_offer_the_model_an_optional_domain_only():
    declaration = FunctionTool(list_documents)._get_declaration()

    schema = declaration.parameters_json_schema
    assert list(schema["properties"]) == ["domain"]
    assert not schema.get("required")
