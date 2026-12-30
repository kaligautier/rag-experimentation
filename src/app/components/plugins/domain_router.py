"""Choose the domain of each question with a model, before the agent reads it."""

import asyncio
import logging
from typing import Any

from google.adk.agents import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.plugins import BasePlugin

from app.components.classifiers.domain_classifier import DomainClassifier
from app.components.tools.custom._session import DOMAIN_KEY, ROUTED_DOMAIN_KEY
from app.config.settings import settings
from app.dependencies import open_rag_repository
from app.services.rag.models import NOT_COVERED, OUT_OF_DOMAIN

logger = logging.getLogger(__name__)

# What was decided for the last question, to read in the State tab of /dev-ui. No tool
# uses it: the session keeps it, and it would be wrong for the next question.
DECISION_KEY = "domain_router"
# The user waits for this choice, and the search works without it.
TIMEOUT_SECONDS = 5.0


class DomainRouterPlugin(BasePlugin):
    """Writes the domain of the question in the state, where the search reads it.

    A domain set by hand always wins. The search covers every document when the model
    answers that no domain covers the subject (``NOT_COVERED``), when it is not sure
    enough of its answer (``OUT_OF_DOMAIN``) and when it fails: nothing is then written.
    """

    def __init__(
        self, name: str = "domain_router", classifier: DomainClassifier | None = None
    ) -> None:
        super().__init__(name)
        self.classifier = classifier or DomainClassifier()

    async def before_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> None:
        """Route the question before the agent reads it."""
        if _has_searched(callback_context):
            return
        state = callback_context.state
        content = callback_context.user_content
        parts = content.parts if content and content.parts else []
        question = "\n".join(part.text for part in parts if part.text)
        decision = None
        if question and not state.get(DOMAIN_KEY):
            decision = await self._decide(question)
        if decision or state.get(DECISION_KEY):
            state[DECISION_KEY] = decision
        if decision and decision["domain"]:
            state[ROUTED_DOMAIN_KEY] = decision["domain"]

    async def _decide(self, question: str) -> dict[str, Any] | None:
        """The domain of the question, and what the model answered.

        The domain is None after a failure, which says nothing about the question.
        Without two domains to choose from, there is no decision and no model is called.
        """
        try:
            async with asyncio.timeout(TIMEOUT_SECONDS):
                domains = await _filled_domains()
                if len(domains) < 2:
                    return None
                if settings.DOMAIN_ROUTER_NOT_COVERED_KEYWORDS:
                    domains[NOT_COVERED] = settings.DOMAIN_ROUTER_NOT_COVERED_KEYWORDS
                choice = await self.classifier.classify(question, domains)
        except Exception as error:
            # The message of the error could quote the question or the key.
            reason = type(error).__name__
            logger.warning("No domain chosen, every document is searched: %s", reason)
            return {"domain": None, "error": reason}
        if choice is None:
            logger.info("Domain of the question: %s, no answer", OUT_OF_DOMAIN)
            return {"domain": OUT_OF_DOMAIN}
        sure = choice.probability >= settings.DOMAIN_ROUTER_THRESHOLD
        domain = choice.domain if sure else OUT_OF_DOMAIN
        logger.info(
            "Domain of the question: %s, the model answered %s (%.2f)",
            domain,
            choice.domain,
            choice.probability,
        )
        return {
            "domain": domain,
            "choice": choice.domain,
            "probability": round(choice.probability, 3),
        }


def _has_searched(context: CallbackContext) -> bool:
    """Whether the first search of this question already used the choice.

    ADK runs the agent again on the same question when the user approves or refuses a
    write: a second choice would limit the next search, which covers every document.
    """
    return any(
        response.name == "search_documents"
        for event in context.session.events
        if event.invocation_id == context.invocation_id
        for response in event.get_function_responses()
    )


async def _filled_domains() -> dict[str, str]:
    """What each domain that holds documents is about: its keywords, or its name.

    The database connection is given back before the model is called.
    """
    async with open_rag_repository() as repository:
        domains = await repository.list_domains()
    return {
        domain.name: domain.keywords or domain.name
        for domain in domains
        if domain.document_count
    }
