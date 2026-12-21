"""The language model of the agent: ADK's Gemini connector or LiteLLM."""

from google.adk.models import BaseLlm

from app.config.settings import settings
from app.utils.error import ConfigurationError

# A bare local server ignores the key, but the client requires one.
LOCAL_API_KEY_PLACEHOLDER = "not-needed"
VERTEX_PREFIX = "vertex_ai/"


def create_agent_model() -> str | BaseLlm:
    """MODEL by name, or LITELLM_MODEL through LiteLLM when it is set."""
    if not settings.LITELLM_MODEL:
        return settings.MODEL
    try:
        from google.adk.models.lite_llm import LiteLlm
    except ImportError as error:
        raise ConfigurationError(
            "LITELLM_MODEL needs the 'litellm' extra: run 'just install-litellm'"
        ) from error
    if settings.LITELLM_API_BASE:
        return LiteLlm(
            model=settings.LITELLM_MODEL,
            api_base=settings.LITELLM_API_BASE.rstrip("/"),
            api_key=(
                settings.LITELLM_API_KEY.get_secret_value()
                if settings.LITELLM_API_KEY
                else LOCAL_API_KEY_PLACEHOLDER
            ),
        )
    if settings.LITELLM_MODEL.startswith(VERTEX_PREFIX):
        # Open models on Vertex AI (Gemma 4) use the project's Google ADC.
        return LiteLlm(
            model=settings.LITELLM_MODEL,
            vertex_project=settings.GOOGLE_CLOUD_PROJECT,
            vertex_location=settings.GOOGLE_CLOUD_LOCATION,
        )
    return LiteLlm(model=settings.LITELLM_MODEL)
