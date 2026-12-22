"""The language model of the agent: Gemma 4, behind the LiteLLM proxy."""

from google.adk.models.lite_llm import LiteLlm

from app.config.settings import settings

# A server without authentication ignores the key, but the client requires one.
API_KEY_PLACEHOLDER = "not-needed"


def create_agent_model() -> LiteLlm:
    """Connect ADK to LITELLM_MODEL on the proxy at LITELLM_API_BASE."""
    key = settings.LITELLM_API_KEY
    return LiteLlm(
        model=settings.LITELLM_MODEL,
        api_base=settings.LITELLM_API_BASE,
        api_key=key.get_secret_value() if key else API_KEY_PLACEHOLDER,
    )
