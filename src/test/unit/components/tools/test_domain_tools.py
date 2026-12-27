"""The agent lists and creates domains; it never deletes nor chooses one."""

from contextlib import asynccontextmanager

import pytest
from google.adk.tools import FunctionTool

from app import dependencies
from app.components.tools.custom.create_domain import create_domain
from app.components.tools.custom.list_domains import list_domains
from app.services.rag.models import DomainRecord
from test.unit.fakes import fake_unit_of_work


@pytest.fixture
def uow(monkeypatch):
    uow = fake_unit_of_work()
    uow.rag.create_domain.return_value = True

    @asynccontextmanager
    async def open_unit_of_work():
        yield uow

    monkeypatch.setattr(dependencies, "open_unit_of_work", open_unit_of_work)
    return uow


async def should_list_each_domain_with_its_number_of_documents(uow, mock_tool_context):
    uow.rag.list_domains.return_value = [
        DomainRecord(name="gr20", document_count=1, chunk_count=26),
        DomainRecord(name="python-ia"),
    ]

    tool = FunctionTool(list_domains)
    result = await tool.run_async(args={}, tool_context=mock_tool_context)

    assert result == {
        "status": "success",
        "domains": [
            {"name": "gr20", "document_count": 1},
            {"name": "python-ia", "document_count": 0},
        ],
    }


async def should_return_a_failed_listing_the_agent_can_read(uow):
    uow.rag.list_domains.side_effect = RuntimeError("secret connection string")

    result = await list_domains()

    assert (result["status"], result["error_code"]) == ("error", "GENERIC_ERROR")
    assert "secret" not in str(result)


@pytest.mark.parametrize(
    ("current", "expected"),
    [
        (None, "still uses no domain"),
        ("gr20", "still uses the domain 'gr20'"),
        ("eval", "indexed in this conversation go into it"),
    ],
)
async def should_create_a_domain_and_say_where_the_documents_go(
    uow, mock_tool_context, current, expected
):
    mock_tool_context.state["domain"] = current

    tool = FunctionTool(create_domain)
    result = await tool.run_async(args={"name": "Eval"}, tool_context=mock_tool_context)

    assert (result["status"], result["name"]) == ("success", "eval")
    assert expected in result["message"]
    # Creating a domain does not move the conversation into it.
    assert mock_tool_context.state["domain"] == current
    [domain] = uow.rag.create_domain.await_args.args
    assert domain.name == "eval"
    uow.commit.assert_awaited_once()


@pytest.mark.parametrize("name", ["python ia", "OOD", "hors-sujet"])
async def should_say_how_to_write_the_name_of_a_domain(uow, mock_tool_context, name):
    result = await create_domain(name, mock_tool_context)

    assert (result["status"], result["error_code"]) == ("error", "INVALID_INPUT")
    assert "letters, digits and hyphens" in result["error"]
    assert "ood and hors-sujet are reserved" in result["error"]
    uow.rag.create_domain.assert_not_awaited()


async def should_say_that_the_domain_exists_already(uow, mock_tool_context):
    uow.rag.create_domain.return_value = False

    result = await create_domain("gr20", mock_tool_context)

    assert (result["status"], result["error_code"]) == ("error", "DUPLICATE_DOMAIN")
    uow.commit.assert_not_awaited()


def should_ask_the_model_for_the_name_only():
    schemas = [
        FunctionTool(tool)._get_declaration().parameters_json_schema or {}
        for tool in (list_domains, create_domain)
    ]

    assert [list(schema.get("properties", {})) for schema in schemas] == [[], ["name"]]
