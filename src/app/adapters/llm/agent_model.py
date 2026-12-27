"""The language model of the agent: Gemma 4, behind the LiteLLM proxy."""

from typing import Any

from google.adk.models.lite_llm import LiteLlm

from app.config.settings import settings

# A server without authentication ignores the key, but the client requires one.
API_KEY_PLACEHOLDER = "not-needed"


def create_agent_model(model: str | None = None, **options: Any) -> LiteLlm:
    """Connect ADK to LITELLM_MODEL, or to another chat model, on the proxy."""
    key = settings.LITELLM_API_KEY
    return LiteLlm(
        model=model or settings.LITELLM_MODEL,
        api_base=settings.LITELLM_API_BASE,
        api_key=key.get_secret_value() if key else API_KEY_PLACEHOLDER,
        **options,
    )
