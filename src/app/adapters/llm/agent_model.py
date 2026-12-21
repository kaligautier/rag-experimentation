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
    # Imported on demand: LiteLLM takes over a second to load and downloads its
    # price map, which the default Gemini path should not pay for.
    from google.adk.models.lite_llm import LiteLlm

    return LiteLlm(model=settings.LITELLM_MODEL, **_destination())


def _destination() -> dict[str, str]:
    """Where LiteLLM sends the requests: a proxy, Vertex AI or its own routing."""
    if settings.LITELLM_API_BASE:
        key = settings.LITELLM_API_KEY
        return {
            "api_base": settings.LITELLM_API_BASE,
            "api_key": key.get_secret_value() if key else API_KEY_PLACEHOLDER,
        }
    if settings.LITELLM_MODEL.startswith(VERTEX_PREFIX):
        # Open models on Vertex AI (Gemma 4) use the project's Google ADC.
        return {
            "vertex_project": settings.GOOGLE_CLOUD_PROJECT,
            "vertex_location": settings.GOOGLE_CLOUD_LOCATION,
        }
    return {}
