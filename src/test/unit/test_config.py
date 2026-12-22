"""
Tests for configuration module.

Tests:
- Settings loading
- Environment variable handling
- Configuration validation
"""

import pytest
from pydantic import ValidationError

AGENT_MODEL = "gemini-4-hydrogen"
EMBEDDING_MODEL = "gemini-embedding-001"


def test_settings_loads_successfully():
    """Test that settings load with required environment variables."""
    from app.config.settings import settings

    # Test that required settings are present and non-empty
    assert settings.GOOGLE_CLOUD_PROJECT is not None
    assert len(settings.GOOGLE_CLOUD_PROJECT) > 0
    assert settings.GOOGLE_CLOUD_LOCATION is not None
    assert len(settings.GOOGLE_CLOUD_LOCATION) > 0
    assert settings.GOOGLE_GENAI_USE_VERTEXAI is True


def test_settings_has_defaults():
    """Test that settings have appropriate default values."""
    from app.config.settings import settings

    assert settings.APP_NAME == "ADK Agent Template"
    assert settings.MODEL == AGENT_MODEL
    assert settings.HOST == "0.0.0.0"
    assert settings.PORT == 8000


def should_default_to_current_gemini_models():
    """Keep the existing agent model and full-quality embedding space."""
    from app.config.settings import RagSettings, Settings

    assert Settings.model_fields["MODEL"].default == AGENT_MODEL
    assert RagSettings.model_fields["EMBEDDING_MODEL"].default == EMBEDDING_MODEL
    assert RagSettings.model_fields["EMBEDDING_DIMENSIONS"].default == 3072


def should_keep_vertex_and_gemini_unless_litellm_is_configured():
    """LiteLLM is opt-in: the defaults still call Google Cloud."""
    from app.config.settings import RagSettings, Settings

    assert RagSettings.model_fields["EMBEDDING_PROVIDER"].default == "vertex"
    assert RagSettings.model_fields["EMBEDDING_QUERY_PREFIX"].default == ""
    assert RagSettings.model_fields["EMBEDDING_DOCUMENT_PREFIX"].default == ""
    assert Settings.model_fields["LITELLM_MODEL"].default == ""
    assert Settings.model_fields["LITELLM_API_BASE"].default == ""


def should_refuse_to_start_litellm_embeddings_without_a_proxy(monkeypatch):
    from app.config.settings import LITELLM_EMBEDDINGS_PROXY_MESSAGE, Settings

    monkeypatch.setenv("RAG_EMBEDDING_PROVIDER", "litellm")

    with pytest.raises(ValidationError, match=LITELLM_EMBEDDINGS_PROXY_MESSAGE):
        Settings(LITELLM_API_BASE="")


def should_start_litellm_embeddings_with_a_proxy(monkeypatch):
    from app.config.settings import Settings

    monkeypatch.setenv("RAG_EMBEDDING_PROVIDER", "litellm")

    configured = Settings(LITELLM_API_BASE="http://127.0.0.1:4000/v1")

    assert configured.rag.EMBEDDING_PROVIDER == "litellm"


@pytest.mark.parametrize(
    "address",
    ["127.0.0.1:4000/v1", "http://127.0.0.1:4000v1", "http://", "ftp://proxy.test/v1"],
)
def should_refuse_a_proxy_address_no_client_can_call(address):
    from app.config.settings import LITELLM_API_BASE_MESSAGE, Settings

    with pytest.raises(ValidationError, match=LITELLM_API_BASE_MESSAGE):
        Settings(LITELLM_API_BASE=address)


@pytest.mark.parametrize("ending", ["", "/", "\n"])
def should_normalize_the_end_of_the_proxy_address(ending):
    from app.config.settings import Settings

    configured = Settings(LITELLM_API_BASE=f"http://127.0.0.1:4000/v1{ending}")

    assert configured.LITELLM_API_BASE == "http://127.0.0.1:4000/v1"


def should_drop_the_whitespace_around_the_litellm_key():
    from app.config.settings import Settings

    configured = Settings(LITELLM_API_KEY=" test-key\r\n")

    assert configured.LITELLM_API_KEY.get_secret_value() == "test-key"


@pytest.mark.parametrize("key", ["test\nkey", "test-key-" + chr(233)])
def should_refuse_a_litellm_key_that_no_header_can_hold(key):
    from app.config.settings import LITELLM_API_KEY_MESSAGE, Settings

    with pytest.raises(ValidationError, match=LITELLM_API_KEY_MESSAGE) as error:
        Settings(LITELLM_API_KEY=key)

    assert key not in str(error.value)


@pytest.mark.parametrize(
    "agent",
    [
        {"LITELLM_MODEL": "openai/local"},
        {"LITELLM_MODEL": "ollama/gemma4", "LITELLM_API_KEY": "test-key"},
    ],
)
def should_refuse_a_litellm_agent_whose_address_is_missing(agent):
    from app.config.settings import LITELLM_MODEL_ADDRESS_MESSAGE, Settings

    with pytest.raises(ValidationError, match=LITELLM_MODEL_ADDRESS_MESSAGE):
        Settings(LITELLM_API_BASE="", **agent)


def should_refuse_a_region_that_litellm_would_replace_with_global():
    from app.config.settings import VERTEX_GLOBAL_ONLY_MESSAGE, Settings

    model = "vertex_ai/google/gemma-4-26b-a4b-it-maas"

    with pytest.raises(ValidationError, match=VERTEX_GLOBAL_ONLY_MESSAGE):
        Settings(LITELLM_MODEL=model, GOOGLE_CLOUD_LOCATION="europe-west1")
    assert Settings(LITELLM_MODEL=model, GOOGLE_CLOUD_LOCATION="global")


@pytest.mark.parametrize(
    "agent",
    [
        {"LITELLM_MODEL": "ollama/gemma4"},
        {"LITELLM_MODEL": "vertex_ai/google/gemma-4", "LITELLM_API_KEY": "test-key"},
        {"LITELLM_MODEL": "openai/local", "LITELLM_API_BASE": "http://proxy.test/v1"},
    ],
)
def should_accept_a_litellm_agent_with_a_known_destination(agent):
    from app.config.settings import Settings

    assert Settings(**agent).LITELLM_MODEL == agent["LITELLM_MODEL"]


def should_report_invalid_settings_without_echoing_their_values(monkeypatch):
    from app.config.settings import LITELLM_EMBEDDINGS_PROXY_MESSAGE, load_settings
    from app.utils.error import ConfigurationError

    monkeypatch.setenv("RAG_EMBEDDING_PROVIDER", "litellm")
    monkeypatch.setenv("LITELLM_API_BASE", "")
    monkeypatch.setenv("LITELLM_API_KEY", "value-that-must-not-leak")

    with pytest.raises(ConfigurationError) as error:
        load_settings()

    report = f"{error.value} {error.value.__cause__}"
    assert LITELLM_EMBEDDINGS_PROXY_MESSAGE in report
    assert "value-that-must-not-leak" not in report


def test_agent_dir_property():
    """Test that AGENT_DIR property returns correct path."""
    from pathlib import Path

    from app.config.settings import settings

    agent_dir = settings.AGENT_DIR

    assert isinstance(agent_dir, str)
    assert agent_dir.endswith("components/agents")
    assert Path(agent_dir).name == "agents"


def test_settings_validation():
    """Test that settings validate required fields."""
    import os
    from unittest.mock import patch

    # Remove required env var temporarily
    with patch.dict(os.environ, {}, clear=True):
        # Should raise ValidationError for missing required fields
        with pytest.raises(ValidationError):
            from app.config.settings import Settings

            Settings()
