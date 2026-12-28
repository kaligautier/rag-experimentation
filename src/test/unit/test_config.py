"""Defaults, validation and error reports of the settings."""

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config.settings import (
    CHUNK_OVERLAP_MESSAGE,
    LITELLM_API_BASE_MESSAGE,
    LITELLM_API_KEY_MESSAGE,
    LOG_LEVEL_MESSAGE,
    RagSettings,
    Settings,
    load_settings,
)
from app.utils.error import ConfigurationError


def should_default_to_gemma_and_embeddinggemma_on_a_local_proxy():
    settings, rag = (
        {name: field.default for name, field in model.model_fields.items()}
        for model in (Settings, RagSettings)
    )

    assert settings["LITELLM_API_BASE"] == "http://127.0.0.1:4000/v1"
    assert settings["LITELLM_MODEL"] == "openai/gemma-4-12b"
    assert rag["EMBEDDING_MODEL"] == "embeddinggemma-2"


def should_start_without_google_cloud(monkeypatch):
    for name in [name for name in os.environ if name.startswith("GOOGLE_")]:
        monkeypatch.delenv(name)

    assert Settings(_env_file=None).GOOGLE_CLOUD_PROJECT == ""


@pytest.mark.parametrize("model", ["", "gemma-4-12b", "vertex_ai/google/gemma-4"])
def should_only_accept_an_agent_model_of_the_proxy(model):
    with pytest.raises(ValidationError, match="LITELLM_MODEL"):
        Settings(LITELLM_MODEL=model)


def should_never_replace_what_embeddinggemma_expects(monkeypatch):
    """A .env written for another model must not change the vectors."""
    monkeypatch.setenv("RAG_EMBEDDING_DIMENSIONS", "3072")
    monkeypatch.setenv("RAG_EMBEDDING_QUERY_PREFIX", "")
    monkeypatch.setenv("RAG_EMBEDDING_DOCUMENT_PREFIX", "")

    rag = Settings().rag

    assert rag.EMBEDDING_DIMENSIONS == 768
    # The model expects a space between each prefix and the text.
    assert rag.EMBEDDING_QUERY_PREFIX == "task: search result | query: "
    assert rag.EMBEDDING_DOCUMENT_PREFIX == "title: none | text: "


@pytest.mark.parametrize(
    "configured", [None, "~/.local/share/rag-experimentation/storage"]
)
def should_keep_the_originals_in_the_home_folder(monkeypatch, configured):
    monkeypatch.setenv("HOME", "/home/hiker")
    monkeypatch.delenv("RAG_STORAGE_PATH", raising=False)
    if configured:
        monkeypatch.setenv("RAG_STORAGE_PATH", configured)

    assert Settings(_env_file=None).rag.STORAGE_PATH == (
        "/home/hiker/.local/share/rag-experimentation/storage"
    )


def should_report_a_wrong_rag_setting_at_start_up(monkeypatch):
    monkeypatch.setenv("RAG_EMBEDDING_BATCH_SIZE", "0")

    with pytest.raises(ConfigurationError, match="EMBEDDING_BATCH_SIZE"):
        load_settings()


@pytest.mark.parametrize(
    ("name", "value"), [("RAG_CHUNK_SIZE", "50"), ("RAG_CHUNK_OVERLAP", "300")]
)
def should_refuse_at_start_up_an_overlap_as_long_as_a_chunk(monkeypatch, name, value):
    monkeypatch.setenv("RAG_CHUNK_SIZE", "300")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "50")
    monkeypatch.setenv(name, value)

    with pytest.raises(ConfigurationError, match=CHUNK_OVERLAP_MESSAGE):
        load_settings()


def should_accept_a_log_level_in_any_case():
    assert Settings(LOG_LEVEL="info").LOG_LEVEL == "INFO"
    with pytest.raises(ValidationError, match=LOG_LEVEL_MESSAGE):
        Settings(LOG_LEVEL="verbose")


def should_not_serve_the_development_interface_by_default():
    assert Settings.model_fields["DEV_UI"].default is False


@pytest.mark.parametrize(
    "address",
    [
        "",
        "127.0.0.1:4000/v1",
        "http://127.0.0.1:4000v1",
        "http://",
        "ftp://proxy.test/v1",
    ],
)
def should_refuse_a_proxy_address_no_client_can_call(address):
    with pytest.raises(ValidationError, match=LITELLM_API_BASE_MESSAGE):
        Settings(LITELLM_API_BASE=address)


@pytest.mark.parametrize("ending", ["", "/", "\n"])
def should_normalize_the_end_of_the_proxy_address(ending):
    configured = Settings(LITELLM_API_BASE=f"http://127.0.0.1:4000/v1{ending}")

    assert configured.LITELLM_API_BASE == "http://127.0.0.1:4000/v1"


def should_drop_the_whitespace_around_the_litellm_key():
    configured = Settings(LITELLM_API_KEY=" test-key\r\n")

    assert configured.LITELLM_API_KEY.get_secret_value() == "test-key"


@pytest.mark.parametrize("key", ["test\nkey", "test-key-" + chr(233)])
def should_refuse_a_litellm_key_that_no_header_can_hold(key):
    with pytest.raises(ValidationError, match=LITELLM_API_KEY_MESSAGE) as error:
        Settings(LITELLM_API_KEY=key)

    assert key not in str(error.value)


@pytest.mark.parametrize("blank", ["", " \n"])
def should_take_a_blank_admin_token_for_none(blank):
    assert Settings(ADMIN_API_TOKEN=blank).ADMIN_API_TOKEN is None
    configured = Settings(ADMIN_API_TOKEN="admin-token\n")
    assert configured.ADMIN_API_TOKEN.get_secret_value() == "admin-token"


def should_report_invalid_settings_without_echoing_their_values(monkeypatch):
    monkeypatch.setenv("LITELLM_API_BASE", "address-that-must-not-leak")
    monkeypatch.setenv("LITELLM_API_KEY", "key-that-must-not-leak")

    with pytest.raises(ConfigurationError) as error:
        load_settings()

    report = f"{error.value} {error.value.__cause__}"
    assert LITELLM_API_BASE_MESSAGE in report
    assert "must-not-leak" not in report


def should_find_the_agents_next_to_the_settings():
    assert Path(Settings().AGENT_DIR, "root", "agent.py").is_file()
