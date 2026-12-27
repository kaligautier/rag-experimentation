"""Choice of the domain of a question with a decision model.

It asks one typed question and returns a label with its probability, without generating
any text. The model is behind the LiteLLM proxy: see DOMAIN_ROUTER_MODEL.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from google.adk.labs.classifiers import BaseClassifier, Choice, ChoiceAnswer

from app.adapters.llm.decision_model import create_classifier
from app.config.settings import settings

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
        response = await self.classifier.classify(
            input=question,
            questions={"domain": Choice(instructions=INSTRUCTIONS, criteria=domains)},
        )
        answer = response.answers["domain"]
        if not isinstance(answer, ChoiceAnswer):
            return None
        return DomainChoice(
            domain=answer.choice, probability=answer.probabilities[answer.choice]
        )
