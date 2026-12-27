"""One typed question to the decision model, and its answer read back."""

import pytest
from google.adk.labs.classifiers import (
    BaseClassifier,
    ChoiceAnswer,
    ClassifierResponse,
    RefusalAnswer,
)
from pydantic import Field

from app.components.classifiers import domain_classifier
from app.components.classifiers.domain_classifier import DomainChoice, DomainClassifier
from app.config.settings import settings

DOMAINS = {"gr20": "randonnée, Corse", "python-ia": "programmation, Python"}


class FakeModel(BaseClassifier):
    model: str = "fake"
    answer: ChoiceAnswer | RefusalAnswer
    asked: list = Field(default_factory=list)

    async def classify(self, *, input, questions):
        self.asked.append((input, questions))
        return ClassifierResponse(answers={"domain": self.answer})


async def should_ask_for_the_domain_and_keep_its_probability():
    model = FakeModel(
        answer=ChoiceAnswer(
            choice="python-ia", probabilities={"gr20": 0.03, "python-ia": 0.97}
        ),
        asked=[],
    )

    choice = await DomainClassifier(model).classify("C'est quoi un LLM ?", DOMAINS)

    assert choice == DomainChoice(domain="python-ia", probability=0.97)
    [(question, questions)] = model.asked
    # The bare question: Julia-1 chooses worse when it is wrapped in an object.
    assert question == "C'est quoi un LLM ?"
    assert questions["domain"].criteria == DOMAINS


async def should_choose_nothing_when_the_model_declines():
    model = FakeModel(answer=RefusalAnswer())

    assert await DomainClassifier(model).classify("Question", DOMAINS) is None


@pytest.mark.parametrize("model", ["julia-1", "openai/gemma-4-12b"])
def should_use_the_model_of_the_settings(monkeypatch, model):
    created = []
    monkeypatch.setattr(settings, "DOMAIN_ROUTER_MODEL", model)
    monkeypatch.setattr(domain_classifier, "create_classifier", created.append)

    DomainClassifier()

    assert created == [model]
