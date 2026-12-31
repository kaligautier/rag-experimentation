"""One typed question to the decision model, and its answer read back."""

import json

import pytest
from google.adk.labs.classifiers import (
    BaseClassifier,
    ChoiceAnswer,
    ClassifierResponse,
    RefusalAnswer,
)
from opentelemetry.trace import StatusCode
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


SURE = ChoiceAnswer(choice="python-ia", probabilities={"gr20": 0.03, "python-ia": 0.97})
CONTENT = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"


async def should_trace_the_choice_without_the_question_by_default(monkeypatch, spans):
    monkeypatch.setenv(CONTENT, "NO_CONTENT")
    monkeypatch.setattr(settings, "DOMAIN_ROUTER_MODEL", "julia-1")

    await DomainClassifier(FakeModel(answer=SURE)).classify("C'est quoi ?", DOMAINS)

    [span] = spans.get_finished_spans()
    assert span.name == "classify julia-1"
    assert dict(span.attributes) == {
        "gen_ai.operation.name": "classify",
        "gen_ai.request.model": "julia-1",
        "classifier.choice": "python-ia",
        "classifier.probability": 0.97,
    }


async def should_trace_what_the_model_read_when_the_content_is_captured(
    monkeypatch, spans
):
    monkeypatch.setenv(CONTENT, "SPAN_ONLY")

    await DomainClassifier(FakeModel(answer=SURE)).classify("C'est quoi ?", DOMAINS)

    [span] = spans.get_finished_spans()
    sent = {
        name: json.loads(span.attributes[name])
        for name in ("gen_ai.system_instructions", "gen_ai.input.messages")
    }
    assert sent == {
        "gen_ai.system_instructions": [
            {"type": "text", "content": domain_classifier.INSTRUCTIONS}
        ],
        "gen_ai.input.messages": [
            {"role": "user", "parts": [{"type": "text", "content": "C'est quoi ?"}]}
        ],
    }
    assert json.loads(span.attributes["classifier.criteria"]) == DOMAINS
    [answer] = json.loads(span.attributes["gen_ai.output.messages"])
    assert json.loads(answer["parts"][0]["content"]) == SURE.probabilities


async def should_trace_a_failure_without_its_message(monkeypatch, spans):
    async def fail(self, *, input, questions):
        raise ValueError(f"cannot read {input}")

    monkeypatch.setattr(FakeModel, "classify", fail)

    with pytest.raises(ValueError):
        await DomainClassifier(FakeModel(answer=SURE)).classify("Secret", DOMAINS)

    [span] = spans.get_finished_spans()
    assert span.attributes["error.type"] == "ValueError"
    assert span.status.status_code is StatusCode.ERROR
    # The message can quote the question.
    assert (span.status.description, span.events) == (None, ())
