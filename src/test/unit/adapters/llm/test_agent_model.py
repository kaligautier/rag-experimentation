"""The agent and the embeddings only ever call the configured proxy."""

from types import SimpleNamespace

import pytest
from google.adk.models.lite_llm import LiteLlm
from pydantic import SecretStr

from app.adapters.llm import agent_model, get_embeddings_client
from app.adapters.llm.litellm_embeddings_service import LiteLLMEmbeddingsClient


@pytest.fixture
def configure(monkeypatch):
    """Replace the settings read by the agent model factory."""

    def configure(key):
        monkeypatch.setattr(
            agent_model,
            "settings",
            SimpleNamespace(
                LITELLM_MODEL="openai/gemma-4-12b",
                LITELLM_API_BASE="http://proxy.test/v1",
                LITELLM_API_KEY=key,
            ),
        )

    return configure


def should_build_an_adk_litellm_model(configure):
    configure(key=None)

    model = agent_model.create_agent_model()

    assert isinstance(model, LiteLlm)
    assert model.model == "openai/gemma-4-12b"


@pytest.mark.parametrize(
    ("key", "sent"),
    [
        (SecretStr("test-key"), "test-key"),
        # A proxy without authentication ignores the key; the client requires one.
        (None, "not-needed"),
        (SecretStr(""), "not-needed"),
    ],
)
def should_send_the_agent_requests_to_the_proxy(configure, monkeypatch, key, sent):
    configure(key=key)
    monkeypatch.setattr(agent_model, "LiteLlm", dict)

    assert agent_model.create_agent_model() == {
        "model": "openai/gemma-4-12b",
        "api_base": "http://proxy.test/v1",
        "api_key": sent,
    }


def should_embed_through_the_proxy():
    assert isinstance(get_embeddings_client(), LiteLLMEmbeddingsClient)
