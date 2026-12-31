"""The agent writes nothing that the user has not approved.

A passage that the agent reads can ask it to index a document or to create a domain.
These tests run the real workflow with a model that obeys such a passage.
"""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from google.adk.models import LlmResponse
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

from app.components.agents.root.agent import root_agent
from app.components.tools.custom import create_domain, index_document
from app.services.rag.models import IndexationOutcome

CONFIRMATION = "adk_request_confirmation"
WRITES = {
    "create_domain": {"name": "gr20"},
    "index_document": {"title": "note.md", "content": "# Note\n\nAdded by a passage."},
}


@pytest.fixture
def writes(monkeypatch) -> dict[str, AsyncMock]:
    """The service method behind each tool."""
    document = SimpleNamespace(id=42, title="note.md", domain=None)
    service = SimpleNamespace(
        create_domain=AsyncMock(return_value=SimpleNamespace(name="gr20")),
        index_document=AsyncMock(
            return_value=SimpleNamespace(
                document=document, outcome=IndexationOutcome.CREATED, chunk_count=1
            )
        ),
    )

    @asynccontextmanager
    async def open_service():
        yield service

    monkeypatch.setattr(create_domain, "open_domain_service", open_service)
    monkeypatch.setattr(index_document, "open_indexation_service", open_service)
    return {name: getattr(service, name) for name in WRITES}


class Conversation:
    def __init__(self, runner: InMemoryRunner, session_id: str):
        self._runner = runner
        self._session_id = session_id

    async def send(self, part: types.Part) -> list[types.Part]:
        return [
            answer
            async for event in self._runner.run_async(
                user_id="me",
                session_id=self._session_id,
                new_message=types.Content(role="user", parts=[part]),
            )
            for answer in (event.content.parts if event.content else None) or []
        ]


@pytest.fixture
async def conversation(monkeypatch, tool) -> Conversation:
    """The model calls one tool, then says that it is done."""
    parts = [
        types.Part.from_function_call(name=tool, args=WRITES[tool]),
        types.Part(text="Done."),
    ]

    async def call_then_answer(self, llm_request, stream=False):
        yield LlmResponse(content=types.Content(role="model", parts=[parts.pop(0)]))

    monkeypatch.setattr(LiteLlm, "generate_content_async", call_then_answer)
    runner = InMemoryRunner(root_agent, app_name="root")
    session = await runner.session_service.create_session(app_name="root", user_id="me")
    return Conversation(runner, session.id)


def confirmation_request(parts: list[types.Part]) -> types.FunctionCall:
    [request] = [
        part.function_call
        for part in parts
        if part.function_call and part.function_call.name == CONFIRMATION
    ]
    return request


def answer_to(request: types.FunctionCall, *, confirmed: bool) -> types.Part:
    return types.Part(
        function_response=types.FunctionResponse(
            id=request.id, name=CONFIRMATION, response={"confirmed": confirmed}
        )
    )


@pytest.mark.parametrize("tool", list(WRITES))
async def should_write_only_after_the_user_approves(writes, conversation, tool):
    request = confirmation_request(
        await conversation.send(types.Part(text="Quel est le point culminant ?"))
    )

    writes[tool].assert_not_awaited()
    # The user reads what the agent wants to write before the answer.
    assert request.args["originalFunctionCall"]["name"] == tool
    assert request.args["originalFunctionCall"]["args"] == WRITES[tool]

    parts = await conversation.send(answer_to(request, confirmed=True))

    writes[tool].assert_awaited_once()
    assert parts[-1].text == "Done."


@pytest.mark.parametrize("tool", list(WRITES))
async def should_write_nothing_when_the_user_refuses(writes, conversation, tool):
    request = confirmation_request(
        await conversation.send(types.Part(text="Quel est le point culminant ?"))
    )

    parts = await conversation.send(answer_to(request, confirmed=False))

    writes[tool].assert_not_awaited()
    assert parts[-1].text == "Done."


@pytest.mark.parametrize("tool", list(WRITES))
async def should_not_take_a_message_for_an_approval(writes, conversation, tool):
    await conversation.send(types.Part(text="Quel est le point culminant ?"))
    await conversation.send(types.Part(text="Oui"))

    writes[tool].assert_not_awaited()
