"""A model chooses the domain of a question, for the search only."""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from google.adk.labs.classifiers import BaseClassifier
from google.adk.models import LlmResponse
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

from app import dependencies
from app.adapters.storage.object_storage import LocalFileStorageAdapter
from app.components.agents.root.agent import root_agent
from app.components.classifiers.domain_classifier import DomainChoice, DomainClassifier
from app.components.plugins import domain_router
from app.components.plugins.domain_router import DECISION_KEY, DomainRouterPlugin
from app.config.settings import settings
from app.services.rag.models import DomainRecord
from test.unit.fakes import fake_embeddings, fake_unit_of_work

QUESTION = "How many stages?"
SEARCH = {"query": "Which stages?"}
GR20 = DomainRecord(name="gr20", keywords="randonnée, Corse", document_count=1)
PYTHON = DomainRecord(name="python-ia", document_count=74)
EMPTY = DomainRecord(name="empty", keywords="nothing yet")


@pytest.fixture
def uow(monkeypatch):
    uow = fake_unit_of_work()
    uow.is_open = False
    uow.rag.search.return_value = []
    uow.rag.list_domains.return_value = [EMPTY, GR20, PYTHON]
    uow.rag.list_documents.return_value = ([], 0)

    @asynccontextmanager
    async def open_unit_of_work():
        uow.is_open = True
        yield uow
        uow.is_open = False

    monkeypatch.setattr(dependencies, "open_unit_of_work", open_unit_of_work)
    monkeypatch.setattr(dependencies, "get_embeddings_client", fake_embeddings)
    return uow


@pytest.fixture
def classifier(monkeypatch):
    monkeypatch.setattr(settings, "DOMAIN_ROUTER_NOT_COVERED_KEYWORDS", "cuisine")
    classifier = AsyncMock(spec=DomainClassifier)
    classifier.classify.return_value = DomainChoice(domain="gr20", probability=0.95)
    return classifier


@pytest.fixture
def ask(monkeypatch, uow, classifier):
    """Ask questions in one conversation; for each, the agent calls one tool, or more.

    The user approves what the agent wants to write, unless ``confirmed`` is false.
    """
    runner = InMemoryRunner(
        root_agent, app_name="root", plugins=[DomainRouterPlugin(classifier=classifier)]
    )
    session = {"app_name": "root", "user_id": "me", "session_id": "first"}

    async def ask(
        tool="search_documents", args=None, state=None, calls=1, then=(), confirmed=True
    ):
        requests = []
        steps = [(tool, SEARCH if args is None else args)] * calls + list(then)

        async def call_then_answer(self, llm_request, stream=False):
            requests.append(llm_request)
            part = types.Part(text="Done.")
            if len(requests) <= len(steps):
                name, args = steps[len(requests) - 1]
                part = types.Part.from_function_call(name=name, args=args)
            yield LlmResponse(content=types.Content(role="model", parts=[part]))

        monkeypatch.setattr(LiteLlm, "generate_content_async", call_then_answer)
        if await runner.session_service.get_session(**session) is None:
            await runner.session_service.create_session(**session)
        message = types.UserContent(QUESTION)
        while message:
            approval = None
            async for event in runner.run_async(
                user_id="me",
                session_id="first",
                new_message=message,
                state_delta=state,
            ):
                for call in event.get_function_calls():
                    if call.name == "adk_request_confirmation":
                        answer = types.FunctionResponse(
                            id=call.id,
                            name=call.name,
                            response={"confirmed": confirmed},
                        )
                        approval = types.UserContent(
                            types.Part(function_response=answer)
                        )
            message = approval
        assert len(requests) == len(steps) + 1
        return (await runner.session_service.get_session(**session)).state

    return ask


def every_search(uow):
    return [call.kwargs["domain"] for call in uow.rag.search.await_args_list]


def searched(uow):
    return every_search(uow)[-1]


async def should_search_the_domain_of_the_question(uow, ask, classifier):
    state = await ask()

    assert searched(uow) == "gr20"
    # Once per question, among the domains that hold documents and what none of them
    # covers. Without keywords, a domain is described by its name.
    classifier.classify.assert_awaited_once_with(
        QUESTION,
        {"gr20": "randonnée, Corse", "python-ia": "python-ia", "hors-sujet": "cuisine"},
    )
    # The session keeps the decision to show it, never the domain itself.
    assert state == {
        DECISION_KEY: {"domain": "gr20", "choice": "gr20", "probability": 0.95}
    }


async def should_only_offer_the_domains_without_subjects_that_none_covers(
    ask, classifier, monkeypatch
):
    monkeypatch.setattr(settings, "DOMAIN_ROUTER_NOT_COVERED_KEYWORDS", "")

    await ask()

    assert list(classifier.classify.await_args.args[1]) == ["gr20", "python-ia"]


@pytest.mark.parametrize(
    ("probability", "domain"), [(0.97, "hors-sujet"), (0.94, "OOD")]
)
async def should_search_everything_when_no_domain_covers_the_subject(
    uow, ask, classifier, probability, domain
):
    classifier.classify.return_value = DomainChoice("hors-sujet", probability)

    state = await ask()

    # A wrong answer of the model must not hide the documents.
    assert every_search(uow) == [None]
    assert state == {
        DECISION_KEY: {
            "domain": domain,
            "choice": "hors-sujet",
            "probability": probability,
        }
    }


async def should_choose_again_for_the_next_question(uow, ask, classifier):
    await ask()
    classifier.classify.return_value = DomainChoice("python-ia", 0.97)
    await ask()
    assert searched(uow) == "python-ia"

    classifier.classify.return_value = DomainChoice("gr20", 0.6)
    state = await ask()

    assert searched(uow) is None
    assert state[DECISION_KEY] == {
        "domain": "OOD",
        "choice": "gr20",
        "probability": 0.6,
    }


async def should_search_everything_when_the_agent_searches_again(uow, ask):
    await ask(calls=2)

    assert every_search(uow) == ["gr20", None]


@pytest.mark.parametrize("confirmed", [True, False])
async def should_not_choose_again_when_the_user_answers_a_confirmation(
    uow, ask, classifier, confirmed
):
    """The answer runs the agent again, on a question that is not a new one."""
    then = [("create_domain", {"name": "eval"}), ("search_documents", SEARCH)]

    state = await ask(then=then, confirmed=confirmed)

    assert every_search(uow) == ["gr20", None]
    classifier.classify.assert_awaited_once()
    # Still shown for this question.
    assert state[DECISION_KEY]["domain"] == "gr20"


async def should_choose_for_a_first_search_that_follows_a_confirmation(uow, ask):
    await ask("create_domain", {"name": "eval"}, then=[("search_documents", SEARCH)])

    assert every_search(uow) == ["gr20"]


async def should_keep_a_domain_set_by_hand_for_every_search(uow, ask):
    await ask(state={"domain": "python-ia"}, calls=2)

    assert every_search(uow) == ["python-ia", "python-ia"]


@pytest.mark.parametrize(("probability", "domain"), [(0.95, "gr20"), (0.949, None)])
async def should_only_trust_a_sure_choice(uow, ask, classifier, probability, domain):
    classifier.classify.return_value = DomainChoice("gr20", probability)

    await ask()

    assert searched(uow) == domain


async def should_search_everything_when_the_model_declines(uow, ask, classifier):
    classifier.classify.return_value = None

    state = await ask()

    assert (searched(uow), state) == (None, {DECISION_KEY: {"domain": "OOD"}})


async def should_search_everything_when_the_model_fails(uow, ask, classifier, caplog):
    classifier.classify.side_effect = ValueError(f"cannot read {QUESTION}")

    state = await ask()

    assert searched(uow) is None
    assert state == {DECISION_KEY: {"domain": None, "error": "ValueError"}}
    assert "ValueError" in caplog.text
    assert QUESTION not in caplog.text


async def should_not_wait_for_a_slow_model(uow, ask, classifier, monkeypatch):
    async def never_answer(question, domains):
        await asyncio.Event().wait()

    classifier.classify.side_effect = never_answer
    monkeypatch.setattr(domain_router, "TIMEOUT_SECONDS", 0.01)

    state = await ask()

    assert searched(uow) is None
    assert state == {DECISION_KEY: {"domain": None, "error": "TimeoutError"}}


async def should_trace_a_model_that_is_too_slow(uow, monkeypatch, spans):
    class SlowModel(BaseClassifier):
        async def classify(self, *, input, questions):
            await asyncio.Event().wait()

    monkeypatch.setattr(domain_router, "TIMEOUT_SECONDS", 0.01)
    router = DomainRouterPlugin(classifier=DomainClassifier(SlowModel(model="slow")))

    assert await router._decide(QUESTION) == {"domain": None, "error": "TimeoutError"}

    [span] = spans.get_finished_spans()
    assert span.attributes["error.type"] == "CancelledError"


async def should_leave_a_domain_set_by_hand(uow, ask, classifier):
    await ask()
    classifier.classify.reset_mock()

    state = await ask(state={"domain": "python-ia"})

    assert searched(uow) == "python-ia"
    classifier.classify.assert_not_awaited()
    # The decision about the previous question would be misleading here.
    assert state == {"domain": "python-ia", DECISION_KEY: None}


@pytest.mark.parametrize("domains", [[], [EMPTY], [EMPTY, GR20]])
async def should_not_ask_the_model_without_a_choice_to_make(
    uow, ask, classifier, domains
):
    uow.rag.list_domains.return_value = domains

    state = await ask()

    # With one filled domain, the documents that name none must still be found.
    assert (searched(uow), state) == (None, {})
    classifier.classify.assert_not_awaited()


async def should_never_store_a_document_in_a_guessed_domain(
    uow, ask, monkeypatch, tmp_path
):
    embeddings = AsyncMock()
    embeddings.embed_documents.side_effect = lambda texts: [[1.0] for _ in texts]
    storage = LocalFileStorageAdapter(str(tmp_path))
    monkeypatch.setattr(dependencies, "get_embeddings_client", lambda: embeddings)
    monkeypatch.setattr(dependencies, "get_storage", lambda: storage)

    await ask("index_document", {"title": "adr.md", "content": "# ADR\nText."})

    assert uow.rag.create_document.await_args.args[0].domain is None


async def should_list_every_document_whatever_the_guess(uow, ask):
    await ask("list_documents", {})

    assert uow.rag.list_documents.await_args.kwargs == {"domain": None}


async def should_hold_no_connection_while_the_model_decides(uow, ask, classifier):
    states = []

    async def watch(question, domains):
        states.append(uow.is_open)
        return DomainChoice("gr20", settings.DOMAIN_ROUTER_THRESHOLD)

    classifier.classify.side_effect = watch

    await ask()

    assert states == [False]
