"""The domain of an ADK session limits the agent's tools, without the model."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from google.adk.models import LlmResponse
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

from app import dependencies
from app.components.agents.root.agent import root_agent
from app.components.tools.custom._session import session_domain
from app.components.tools.custom.search_documents import search_documents
from app.utils.error import InvalidInputError
from test.unit.fakes import fake_unit_of_work


@pytest.fixture
def uow(monkeypatch):
    uow = fake_unit_of_work()
    uow.rag.search.return_value = []

    @asynccontextmanager
    async def open_unit_of_work():
        yield uow

    monkeypatch.setattr(dependencies, "open_unit_of_work", open_unit_of_work)
    monkeypatch.setattr(dependencies, "get_embeddings_client", AsyncMock)
    return uow


@pytest.mark.parametrize(
    ("state", "searched"), [({"domain": "GR20"}, "gr20"), ({}, None)]
)
async def should_search_the_domain_of_the_session_only(
    uow, monkeypatch, state, searched
):
    requests = []

    async def search_then_answer(self, llm_request, stream=False):
        requests.append(llm_request.model_dump_json())
        part = (
            types.Part.from_function_call(
                name="search_documents", args={"query": "Which stages?"}
            )
            if len(requests) == 1
            else types.Part(text="Done.")
        )
        yield LlmResponse(content=types.Content(role="model", parts=[part]))

    monkeypatch.setattr(LiteLlm, "generate_content_async", search_then_answer)
    runner = InMemoryRunner(root_agent, app_name="root")
    await runner.session_service.create_session(
        app_name="root", user_id="me", session_id="first", state=state
    )

    async for _ in runner.run_async(
        user_id="me",
        session_id="first",
        new_message=types.UserContent("How many stages?"),
    ):
        pass

    parameters, _ = uow.rag.search.await_args.args
    assert parameters.domain == searched
    # The model is not told: it can neither forget the domain nor pick another.
    assert "gr20" not in "".join(requests).lower()


@pytest.mark.parametrize("value", [None, ""])
def should_use_every_document_once_the_domain_is_cleared(mock_tool_context, value):
    mock_tool_context.state["domain"] = value

    assert session_domain(mock_tool_context) is None


@pytest.mark.parametrize(
    "value", ["python ia", "python_ia", "OOD", "hors-sujet", ["gr20"], 20]
)
async def should_refuse_a_wrong_domain_rather_than_search_everything(
    uow, mock_tool_context, value
):
    mock_tool_context.state["domain"] = value

    with pytest.raises(InvalidInputError):
        session_domain(mock_tool_context)
    result = await search_documents("Question", tool_context=mock_tool_context)

    assert (result["status"], result["error_code"]) == ("error", "INVALID_INPUT")
    uow.rag.search.assert_not_awaited()
