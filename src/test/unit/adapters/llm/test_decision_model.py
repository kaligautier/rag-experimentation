"""The decision model is asked through the LiteLLM proxy."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import litellm
import pytest
from google.adk.labs.classifiers import Binary, Choice, LlmClassifier
from google.genai import types

from app.adapters.llm.decision_model import (
    LiteLLMDecisionClassifier,
    create_classifier,
)
from app.config.settings import settings

QUESTIONS = {"domain": Choice(instructions="Which?", criteria={"gr20": "A", "b": None})}


@pytest.fixture
def proxy(monkeypatch):
    def answer(choice):
        response = SimpleNamespace(
            model="julia-1",
            answers={
                "domain": SimpleNamespace(
                    type="choice",
                    choice=choice,
                    probabilities={"gr20": 0.9, "b": 0.1},
                    confidence=None,
                )
            },
        )
        call = AsyncMock(return_value=response)
        monkeypatch.setattr(litellm, "asystemone", call)
        return call

    return answer


async def should_ask_the_proxy_and_keep_the_probabilities(proxy):
    call = proxy("gr20")

    response = await LiteLLMDecisionClassifier(model="julia-1").classify(
        input="Question", questions=QUESTIONS
    )

    answer = response.answers["domain"]
    assert (answer.choice, answer.probabilities["gr20"]) == ("gr20", 0.9)
    sent = call.await_args.kwargs
    assert sent["model"] == "litellm_proxy/julia-1"
    assert sent["api_base"] == settings.LITELLM_API_BASE
    assert sent["state"] == "Question"
    assert sent["questions"] == {
        "domain": {
            "type": "choice",
            "instructions": "Which?",
            "criteria": {"gr20": "A", "b": None},
        }
    }
    # A stopped model must not make the user wait while the proxy tries it again.
    assert sent["extra_headers"] == {"x-litellm-num-retries": "0"}


async def should_refuse_a_label_that_was_not_offered(proxy):
    proxy("python-ia")
    classifier = LiteLLMDecisionClassifier(model="julia-1")

    with pytest.raises(ValueError, match="one of the labels"):
        await classifier.classify(input="Question", questions=QUESTIONS)


@pytest.mark.parametrize(
    ("text", "questions"),
    [
        (types.UserContent("Question"), QUESTIONS),
        ("Question", {"domain": Binary(instructions="Is it?")}),
    ],
)
async def should_refuse_what_it_cannot_ask(proxy, text, questions):
    call = proxy("gr20")
    classifier = LiteLLMDecisionClassifier(model="julia-1")

    with pytest.raises(ValueError, match="supported"):
        await classifier.classify(input=text, questions=questions)
    call.assert_not_awaited()


def should_use_a_decision_model_or_a_chat_model():
    decision = create_classifier("julia-1")
    chat = create_classifier("openai/gemma-4-12b")

    assert isinstance(decision, LiteLLMDecisionClassifier)
    assert decision.model == "julia-1"
    assert isinstance(chat, LlmClassifier)
    assert chat.model.model == "openai/gemma-4-12b"
