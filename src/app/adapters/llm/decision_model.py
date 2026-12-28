"""The model that chooses a domain, behind the LiteLLM proxy.

It is a decision model, such as Julia-1, which picks a label with a probability and
writes no text, or a chat model, such as Gemma 4, which is asked for the probabilities.
"""

from collections.abc import Mapping
from typing import ClassVar

import litellm
from google.adk.labs.classifiers import (
    BaseClassifier,
    Choice,
    ChoiceAnswer,
    ClassifierInput,
    ClassifierResponse,
    LlmClassifier,
    Question,
)
from google.genai import types

from app.adapters.llm.agent_model import API_KEY_PLACEHOLDER, create_agent_model
from app.config.settings import settings


def create_classifier(model: str) -> BaseClassifier:
    """Ask a chat model when the name starts with openai/, as in LITELLM_MODEL."""
    if not model.startswith("openai/"):
        return LiteLLMDecisionClassifier(model=model)
    return LlmClassifier(
        # Gemma 4 would think first, and the question waits for this answer.
        model=create_agent_model(
            model, extra_body={"chat_template_kwargs": {"enable_thinking": False}}
        ),
        generate_content_config=types.GenerateContentConfig(temperature=0),
    )


class LiteLLMDecisionClassifier(BaseClassifier):
    """Answers `Choice` questions about a text with a decision model.

    ADK's own class for these models only speaks the format of Gemini: this one uses the
    System One format of LiteLLM.
    """

    _CLIENT_LABEL_KIND: ClassVar[str] = "litellm"

    async def classify(
        self, *, input: ClassifierInput, questions: Mapping[str, Question]
    ) -> ClassifierResponse:
        """Ask every question in one request.

        Raises:
            ValueError: The input is not a text, a question is not a `Choice`, or the
                answer is not one of its labels.
        """
        if isinstance(input, types.Content):
            raise ValueError("Only texts are supported")
        choices = {
            name: question
            for name, question in questions.items()
            if isinstance(question, Choice)
        }
        if len(choices) != len(questions):
            raise ValueError("Only Choice questions are supported")
        key = settings.LITELLM_API_KEY
        response = await litellm.asystemone(
            model=f"litellm_proxy/{self.model}",
            api_base=settings.LITELLM_API_BASE,
            api_key=key.get_secret_value() if key else API_KEY_PLACEHOLDER,
            state=input,
            questions={
                name: question.model_dump(exclude_none=True)
                for name, question in choices.items()
            },
            # The proxy would try a stopped model again for five seconds.
            extra_headers={"x-litellm-num-retries": "0"},
        )
        return ClassifierResponse(
            answers={
                name: _choice_answer(question, response.answers[name])
                for name, question in choices.items()
            },
            model_version=response.model,
        )


def _choice_answer(question: Choice, answer) -> ChoiceAnswer:
    if answer.type != "choice" or answer.choice not in question.criteria:
        raise ValueError("The decision model did not choose one of the labels")
    return ChoiceAnswer(
        choice=answer.choice,
        probabilities=dict(answer.probabilities),
        confidence=answer.confidence,
    )
