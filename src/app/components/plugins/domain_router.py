"""Choose the domain of each question with a model, before the agent reads it."""

import asyncio
import logging
from typing import Any

from google.adk.agents import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.labs.classifiers import BaseClassifier, Choice, ChoiceAnswer
from google.adk.plugins import BasePlugin

from app.adapters.llm.decision_model import create_classifier
from app.components.tools.custom._session import ROUTED_DOMAIN_KEY
from app.config.settings import settings
from app.dependencies import open_rag_repository

logger = logging.getLogger(__name__)

# A domain has no description: the titles of its newest documents say what it is about.
TITLES_PER_DOMAIN = 10
# What was decided for the last question, to read in the State tab of /dev-ui. The tools
# never use it: the session keeps it, and it would be wrong for the next question.
DECISION_KEY = "domain_router"
# The user waits for this choice, and the search works without it.
TIMEOUT_SECONDS = 10.0
# No domain can have this name: it holds characters that a name refuses.
OTHER = "(other)"


class DomainRouterPlugin(BasePlugin):
    """Writes the domain of the question in the state, where the search reads it.

    A domain set by hand always wins. When the model hesitates or fails, nothing is
    written and the search covers every document.
    """

    def __init__(
        self, name: str = "domain_router", classifier: BaseClassifier | None = None
    ) -> None:
        super().__init__(name)
        self.classifier = classifier or create_classifier(settings.DOMAIN_ROUTER_MODEL)

    async def before_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> None:
        """Route the question before the agent reads it."""
        content = callback_context.user_content
        parts = content.parts if content and content.parts else []
        question = "\n".join(part.text for part in parts if part.text)
        if not question or callback_context.state.get("domain"):
            return
        try:
            async with asyncio.timeout(TIMEOUT_SECONDS):
                decision = await self._decide(question)
        except Exception as error:
            # The message of the error could quote the question or the key.
            logger.warning(
                "No domain chosen, every document is searched: %s",
                type(error).__name__,
            )
            decision = {"searched": None, "error": type(error).__name__}
        callback_context.state[DECISION_KEY] = decision
        if decision["searched"]:
            callback_context.state[ROUTED_DOMAIN_KEY] = decision["searched"]

    async def _decide(self, question: str) -> dict[str, Any]:
        """The domain to search, or None for all, and what the model answered."""
        subjects = await _subjects()
        if not subjects:
            return {"searched": None}
        response = await self.classifier.classify(
            input=question,
            questions={
                "domain": Choice(
                    instructions="Which group of documents can answer this question?",
                    criteria=subjects
                    | {OTHER: "Another subject, or several of these groups"},
                )
            },
        )
        answer = response.answers["domain"]
        if not isinstance(answer, ChoiceAnswer):
            return {"searched": None}
        probability = answer.probabilities[answer.choice]
        logger.info("Domain router: %s (%.2f)", answer.choice, probability)
        sure = probability >= settings.DOMAIN_ROUTER_THRESHOLD
        return {
            "searched": answer.choice if sure and answer.choice != OTHER else None,
            "choice": answer.choice,
            "probability": round(probability, 3),
        }


async def _subjects() -> dict[str, str]:
    """What each domain is about, without the empty ones.

    The database connection is given back before the model is called.
    """
    async with open_rag_repository() as repository:
        subjects = {}
        for domain in await repository.list_domains():
            if domain.document_count:
                documents, _ = await repository.list_documents(
                    TITLES_PER_DOMAIN, domain=domain.name
                )
                titles = ", ".join(document.title for document in documents)
                subjects[domain.name] = f"Documents: {titles}"
        return subjects
