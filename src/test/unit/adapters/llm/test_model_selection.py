"""Settings select the embedding provider and the agent's language model."""

from types import SimpleNamespace

import pytest
from google.adk.models.lite_llm import LiteLlm
from pydantic import SecretStr

from app.adapters import llm
from app.adapters.llm import agent_model
from app.adapters.llm.embeddings_service import EmbeddingsClient
from app.adapters.llm.litellm_embeddings_service import LiteLLMEmbeddingsClient


@pytest.fixture
def configure(monkeypatch):
    """Replace the settings read by the agent model factory."""

    def configure(**overrides):
        values = {
            "MODEL": "gemini-test",
            "LITELLM_MODEL": "",
            "LITELLM_API_BASE": "",
            "LITELLM_API_KEY": None,
            "GOOGLE_CLOUD_PROJECT": "model-test-project",
            "GOOGLE_CLOUD_LOCATION": "global",
        }
        monkeypatch.setattr(
            agent_model, "settings", SimpleNamespace(**(values | overrides))
        )

    return configure


@pytest.fixture
def litellm_arguments(monkeypatch):
    """Make the factory return the arguments it passes to ADK's LiteLlm."""
    monkeypatch.setattr("google.adk.models.lite_llm.LiteLlm", dict)


@pytest.mark.parametrize(
    ("provider", "expected"),
    [("vertex", EmbeddingsClient), ("litellm", LiteLLMEmbeddingsClient)],
)
def should_select_the_embedding_provider_from_settings(monkeypatch, provider, expected):
    monkeypatch.setattr(
        llm,
        "settings",
        SimpleNamespace(rag=SimpleNamespace(EMBEDDING_PROVIDER=provider)),
    )

    assert isinstance(llm.get_embeddings_client(), expected)


def should_keep_the_adk_model_name_without_litellm(configure):
    configure()

    assert agent_model.create_agent_model() == "gemini-test"


def should_build_an_adk_litellm_model_when_litellm_is_configured(configure):
    configure(LITELLM_MODEL="openai/local", LITELLM_API_BASE="http://127.0.0.1:8081/v1")

    model = agent_model.create_agent_model()

    assert isinstance(model, LiteLlm)
    assert model.model == "openai/local"


@pytest.mark.usefixtures("litellm_arguments")
def should_send_the_configured_key_to_a_proxy(configure):
    configure(
        LITELLM_MODEL="openai/active",
        LITELLM_API_BASE="http://127.0.0.1:4000/v1",
        LITELLM_API_KEY=SecretStr("test-key"),
    )

    assert agent_model.create_agent_model() == {
        "model": "openai/active",
        "api_base": "http://127.0.0.1:4000/v1",
        "api_key": "test-key",
    }


@pytest.mark.usefixtures("litellm_arguments")
def should_send_a_placeholder_key_to_a_server_without_authentication(configure):
    configure(LITELLM_MODEL="openai/local", LITELLM_API_BASE="http://127.0.0.1:8081/v1")

    assert agent_model.create_agent_model() == {
        "model": "openai/local",
        "api_base": "http://127.0.0.1:8081/v1",
        "api_key": "not-needed",
    }


@pytest.mark.usefixtures("litellm_arguments")
def should_route_vertex_open_models_with_the_configured_project(configure):
    configure(LITELLM_MODEL="vertex_ai/google/gemma-4-26b-a4b-it-maas")

    assert agent_model.create_agent_model() == {
        "model": "vertex_ai/google/gemma-4-26b-a4b-it-maas",
        "vertex_project": "model-test-project",
        "vertex_location": "global",
    }


@pytest.mark.usefixtures("litellm_arguments")
def should_never_send_a_vertex_model_to_the_embeddings_proxy(configure):
    """The proxy would receive the Google access token."""
    configure(
        LITELLM_MODEL="vertex_ai/google/gemma-4-26b-a4b-it-maas",
        LITELLM_API_BASE="http://127.0.0.1:4000/v1",
        LITELLM_API_KEY=SecretStr("test-key"),
    )

    assert agent_model.create_agent_model() == {
        "model": "vertex_ai/google/gemma-4-26b-a4b-it-maas",
        "vertex_project": "model-test-project",
        "vertex_location": "global",
    }


@pytest.mark.usefixtures("litellm_arguments")
def should_leave_other_providers_to_litellm_routing(configure):
    configure(LITELLM_MODEL="ollama/gemma4")

    assert agent_model.create_agent_model() == {"model": "ollama/gemma4"}
