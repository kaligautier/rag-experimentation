"""The language model of the agent: ADK's Gemini connector or LiteLLM."""

from google.adk.models import BaseLlm

from app.config.settings import settings

# A server without authentication ignores the key, but the client requires one.
API_KEY_PLACEHOLDER = "not-needed"
VERTEX_PREFIX = "vertex_ai/"


def create_agent_model() -> str | BaseLlm:
    """MODEL by name, or LITELLM_MODEL through LiteLLM when it is set."""
    if not settings.LITELLM_MODEL:
        return settings.MODEL
    # Imported on demand: the default Gemini path does not need this connector.
    from google.adk.models.lite_llm import LiteLlm

    return LiteLlm(model=settings.LITELLM_MODEL, **_destination())


def _destination() -> dict[str, str]:
    """Where LiteLLM sends the requests: Vertex AI, a proxy or its own routing."""
    if settings.LITELLM_MODEL.startswith(VERTEX_PREFIX):
        # Open models on Vertex AI (Gemma 4) use the project's Google ADC. Never
        # pass LITELLM_API_BASE here: LiteLLM would send the Google token to it.
        return {
            "vertex_project": settings.GOOGLE_CLOUD_PROJECT,
            "vertex_location": settings.GOOGLE_CLOUD_LOCATION,
        }
    if settings.LITELLM_API_BASE:
        key = settings.LITELLM_API_KEY
        return {
            "api_base": settings.LITELLM_API_BASE,
            "api_key": key.get_secret_value() if key else API_KEY_PLACEHOLDER,
        }
    return {}
