"""A decision model chooses the domain of a question, for the search only."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from google.adk.labs.classifiers import (
    BaseClassifier,
    ChoiceAnswer,
    ClassifierResponse,
    RefusalAnswer,
)
from google.adk.models import LlmResponse
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

from app import dependencies
from app.adapters.storage.object_storage import LocalFileStorageAdapter
from app.components.agents.root.agent import root_agent
from app.components.plugins.domain_router import DECISION_KEY, OTHER, DomainRouterPlugin
from app.services.rag.models import DomainRecord
from test.unit.fakes import fake_unit_of_work


class FakeClassifier(BaseClassifier):
    model: str = "fake"
    choice: str = "gr20"
    probability: float = 0.9
    error: Exception | None = None
    refused: bool = False
    asked: list = []

    async def classify(self, *, input, questions):
        self.asked.append((input, questions["domain"].criteria))
        if self.error:
            raise self.error
        answer = ChoiceAnswer(
            choice=self.choice, probabilities={self.choice: self.probability}
        )
        return ClassifierResponse(
            answers={"domain": RefusalAnswer() if self.refused else answer}
        )


@pytest.fixture
def uow(monkeypatch):
    uow = fake_unit_of_work()
    uow.open = False
    uow.rag.search.return_value = []
    uow.rag.list_domains.return_value = [
        DomainRecord(name="empty"),
        DomainRecord(name="gr20", document_count=1, chunk_count=26),
    ]
    uow.rag.list_documents.return_value = ([SimpleNamespace(title="GR20.md")], 1)

    @asynccontextmanager
    async def open_unit_of_work():
        uow.open = True
        yield uow
        uow.open = False

    monkeypatch.setattr(dependencies, "open_unit_of_work", open_unit_of_work)
    monkeypatch.setattr(dependencies, "get_embeddings_client", AsyncMock)
    return uow


@pytest.fixture
def ask(monkeypatch):
    """Ask one question; the agent calls the given tool, then answers."""

    async def ask(classifier, tool="search_documents", args=None, state=None):
        requests = []

        async def call_then_answer(self, llm_request, stream=False):
            requests.append(llm_request)
            call = types.Part.from_function_call(
                name=tool, args={"query": "Which stages?"} if args is None else args
            )
            part = call if len(requests) == 1 else types.Part(text="Done.")
            yield LlmResponse(content=types.Content(role="model", parts=[part]))

        monkeypatch.setattr(LiteLlm, "generate_content_async", call_then_answer)
        runner = InMemoryRunner(
            root_agent,
            app_name="root",
            plugins=[DomainRouterPlugin(classifier=classifier)],
        )
        names = {"app_name": "root", "user_id": "me", "session_id": "first"}
        await runner.session_service.create_session(**names, state=state or {})
        async for _ in runner.run_async(
            user_id="me",
            session_id="first",
            new_message=types.UserContent("How many stages?"),
        ):
            pass
        assert len(requests) == 2
        return await runner.session_service.get_session(**names)

    return ask


def searched(uow):
    return uow.rag.search.await_args.args[0].domain


async def should_search_the_domain_of_the_question_and_forget_it(uow, ask):
    classifier = FakeClassifier(asked=[])

    session = await ask(classifier)

    assert searched(uow) == "gr20"
    # The question is routed once, among the domains that hold documents.
    [(question, criteria)] = classifier.asked
    assert question == "How many stages?"
    assert set(criteria) == {"gr20", OTHER}
    assert "GR20.md" in criteria["gr20"]
    # The session only keeps the decision, for whoever wants to check it.
    assert session.state == {
        DECISION_KEY: {"searched": "gr20", "choice": "gr20", "probability": 0.9}
    }


@pytest.mark.parametrize(
    "answer",
    [
        {"probability": 0.5},
        {"choice": OTHER},
        {"refused": True},
        {"error": TimeoutError("How many stages?")},
    ],
)
async def should_search_everything_without_a_sure_answer(uow, ask, caplog, answer):
    session = await ask(FakeClassifier(**answer))

    assert searched(uow) is None
    assert session.state[DECISION_KEY]["searched"] is None
    assert "How many stages?" not in caplog.text


async def should_leave_a_domain_set_by_hand(uow, ask):
    classifier = FakeClassifier(asked=[])

    await ask(classifier, state={"domain": "python-ia"})

    assert searched(uow) == "python-ia"
    assert classifier.asked == []


async def should_not_ask_the_model_without_a_filled_domain(uow, ask):
    uow.rag.list_domains.return_value = [DomainRecord(name="empty")]
    classifier = FakeClassifier(asked=[])

    await ask(classifier)

    assert searched(uow) is None
    assert classifier.asked == []


async def should_never_store_a_document_in_a_guessed_domain(
    uow, ask, monkeypatch, tmp_path
):
    embeddings = AsyncMock()
    embeddings.embed_documents.side_effect = lambda texts: [[1.0] for _ in texts]
    storage = LocalFileStorageAdapter(str(tmp_path))
    monkeypatch.setattr(dependencies, "get_embeddings_client", lambda: embeddings)
    monkeypatch.setattr(dependencies, "get_storage", lambda: storage)

    await ask(
        FakeClassifier(),
        tool="index_document",
        args={"title": "adr.md", "content": "# ADR\nText."},
    )

    assert uow.rag.create_document.await_args.args[0].domain is None


async def should_list_every_document_whatever_the_guess(uow, ask):
    await ask(FakeClassifier(), tool="list_documents", args={})

    assert uow.rag.list_documents.await_args.kwargs == {"domain": None}


async def should_hold_no_connection_while_the_model_decides(uow, ask):
    states = []

    class Watching(FakeClassifier):
        async def classify(self, *, input, questions):
            states.append(uow.open)
            return await super().classify(input=input, questions=questions)

    await ask(Watching())

    assert states == [False]
