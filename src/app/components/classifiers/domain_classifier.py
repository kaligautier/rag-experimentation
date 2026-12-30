"""Choice of the domain of a question with a decision model.

It asks one typed question and returns a label with its probability, without generating
any text. The model is behind the LiteLLM proxy: see DOMAIN_ROUTER_MODEL.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass

from google.adk.labs.classifiers import BaseClassifier, Choice, ChoiceAnswer
from google.adk.telemetry import TelemetryConfig
from opentelemetry.trace import Span

from app.adapters.llm.decision_model import create_classifier
from app.config.settings import settings
from app.utils.tracing import model_call_span

# In French, like the questions that this wording was measured on: see docs/RAG.md.
INSTRUCTIONS = "De quel domaine parle cette question ?"


@dataclass(frozen=True)
class DomainChoice:
    """The most likely domain, and how sure of it the model is."""

    domain: str
    probability: float


class DomainClassifier:
    """Chooses the domain of a question in one request.

    ::

        choice = await DomainClassifier().classify(
            "Où dormir près de Vizzavona ?",
            {"gr20": "randonnée, Corse", "python-ia": "programmation, Python"},
        )
        choice.domain  # "gr20"
    """

    def __init__(self, classifier: BaseClassifier | None = None) -> None:
        self.classifier = classifier or create_classifier(settings.DOMAIN_ROUTER_MODEL)

    async def classify(
        self, question: str, domains: Mapping[str, str]
    ) -> DomainChoice | None:
        """Returns the choice, or ``None`` when the model declined to answer.

        Args:
            question: The question of the user, as it was written
            domains: What each domain is about, in a few words; two domains at least
        """
        choice = Choice(instructions=INSTRUCTIONS, criteria=domains)
        with model_call_span("classify", settings.DOMAIN_ROUTER_MODEL) as span:
            if captures_content():
                _trace_request(span, question, domains)
            response = await self.classifier.classify(
                input=question, questions={"domain": choice}
            )
            answer = response.answers["domain"]
            if not isinstance(answer, ChoiceAnswer):
                return None
            probability = answer.probabilities[answer.choice]
            span.set_attribute("classifier.choice", answer.choice)
            span.set_attribute("classifier.probability", probability)
            if captures_content():
                _trace_answer(span, answer)
        return DomainChoice(domain=answer.choice, probability=probability)


def captures_content() -> bool:
    """Whether the spans may hold texts: the setting that ADK reads for its own.

    It is OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, off by default.
    """
    return TelemetryConfig().should_add_content_to_experimental_spans


def _trace_request(span: Span, question: str, domains: Mapping[str, str]) -> None:
    """Everything the model reads, to ask it again from the trace alone."""
    span.set_attribute("gen_ai.system_instructions", _json([_text(INSTRUCTIONS)]))
    span.set_attribute(
        "gen_ai.input.messages", _json([{"role": "user", "parts": [_text(question)]}])
    )
    span.set_attribute("classifier.criteria", _json(dict(domains)))


def _trace_answer(span: Span, answer: ChoiceAnswer) -> None:
    parts = [_text(_json(dict(answer.probabilities)))]
    span.set_attribute(
        "gen_ai.output.messages", _json([{"role": "assistant", "parts": parts}])
    )


def _text(content: str) -> dict[str, str]:
    return {"type": "text", "content": content}


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)
