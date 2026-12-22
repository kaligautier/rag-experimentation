"""The engine selects the configured PostgreSQL schema; no database is needed."""

import pytest
from pydantic import ValidationError

from app.adapters.persistence import database
from app.config.settings import RagSettings


def should_keep_the_search_path_of_the_connection_by_default():
    assert "server_settings" not in database._connect_args()
    assert database._qualified("rag_chunks") == "rag_chunks"


def should_look_in_the_configured_schema_before_public(monkeypatch):
    monkeypatch.setenv("RAG_DB_SCHEMA", "embeddinggemma_2_768")

    assert database._connect_args()["server_settings"] == {
        "search_path": "embeddinggemma_2_768,public"
    }
    assert database._qualified("rag_chunks") == "embeddinggemma_2_768.rag_chunks"


@pytest.mark.parametrize("name", ["Gemma", "a-b", "a;b", "1a", "a.b", "a" * 64])
def should_refuse_a_schema_name_that_needs_quoting(monkeypatch, name):
    monkeypatch.setenv("RAG_DB_SCHEMA", name)

    with pytest.raises(ValidationError):
        RagSettings()
