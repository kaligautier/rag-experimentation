"""Settings select the embedding provider and the agent's language model."""

import sys
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from app.adapters import llm
from app.adapters.llm import agent_model
from app.adapters.llm.embeddings_service import EmbeddingsClient
from app.adapters.llm.local_embeddings_service import LocalEmbeddingsClient
from app.utils.error import ConfigurationError


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        ("vertex", EmbeddingsClient),
        ("local", LocalEmbeddingsClient),
        ("litellm", LocalEmbeddingsClient),
    ],
)
def should_select_the_embedding_provider_from_settings(monkeypatch, provider, expected):
    monkeypatch.setattr(
        llm,
        "settings",
        SimpleNamespace(rag=SimpleNamespace(EMBEDDING_PROVIDER=provider)),
    )

    assert isinstance(llm.get_embeddings_client(), expected)


def should_keep_the_adk_model_name_without_litellm(monkeypatch):
    monkeypatch.setattr(
        agent_model,
        "settings",
        SimpleNamespace(MODEL="gemini-test", LITELLM_MODEL="", LITELLM_API_BASE=""),
    )

    assert agent_model.create_agent_model() == "gemini-test"


def should_route_a_local_server_through_litellm(monkeypatch):
    pytest.importorskip("litellm")
    from google.adk.models.lite_llm import LiteLlm

    monkeypatch.setattr(
        agent_model,
        "settings",
        SimpleNamespace(
            MODEL="gemini-test",
            LITELLM_MODEL="openai/local",
            LITELLM_API_BASE="http://127.0.0.1:8081/v1/",
            LITELLM_API_KEY=None,
        ),
    )

    model = agent_model.create_agent_model()

    assert isinstance(model, LiteLlm)
    assert model.model == "openai/local"
    assert model._additional_args["api_base"] == "http://127.0.0.1:8081/v1"
    assert model._additional_args["api_key"] == "not-needed"


def should_send_the_configured_key_to_a_proxy(monkeypatch):
    pytest.importorskip("litellm")

    monkeypatch.setattr(
        agent_model,
        "settings",
        SimpleNamespace(
            MODEL="gemini-test",
            LITELLM_MODEL="openai/active",
            LITELLM_API_BASE="http://127.0.0.1:4000/v1",
            LITELLM_API_KEY=SecretStr("test-key"),
        ),
    )

    model = agent_model.create_agent_model()

    assert model._additional_args["api_key"] == "test-key"


def should_route_vertex_open_models_with_the_configured_project(monkeypatch):
    pytest.importorskip("litellm")

    monkeypatch.setattr(
        agent_model,
        "settings",
        SimpleNamespace(
            MODEL="gemini-test",
            LITELLM_MODEL="vertex_ai/google/gemma-4-26b-a4b-it-maas",
            LITELLM_API_BASE="",
            GOOGLE_CLOUD_PROJECT="model-test-project",
            GOOGLE_CLOUD_LOCATION="global",
        ),
    )

    model = agent_model.create_agent_model()

    assert model.model == "vertex_ai/google/gemma-4-26b-a4b-it-maas"
    assert model._additional_args["vertex_project"] == "model-test-project"
    assert model._additional_args["vertex_location"] == "global"
    assert "api_base" not in model._additional_args


def should_explain_how_to_install_litellm_when_it_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "google.adk.models.lite_llm", None)
    monkeypatch.setattr(
        agent_model,
        "settings",
        SimpleNamespace(MODEL="gemini-test", LITELLM_MODEL="openai/local"),
    )

    with pytest.raises(ConfigurationError, match="just install-litellm"):
        agent_model.create_agent_model()
