"""What the engine writes in the logs, and the versions of pgvector it accepts."""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.adapters.persistence import database


def should_keep_the_stored_texts_out_of_errors_and_logs():
    assert database._async_engine.sync_engine.hide_parameters is True


@pytest.mark.parametrize(
    ("version", "warned"),
    [("0.6.2", True), ("0.7.0", False), ("0.10.1", False), (None, False)],
)
async def should_warn_about_a_pgvector_without_subvector(version, warned, caplog):
    connection = AsyncMock()
    connection.scalar.return_value = version

    with caplog.at_level(logging.WARNING, logger=database.logger.name):
        await database._warn_about_old_pgvector(connection)

    assert ("Update the extension" in caplog.text) is warned


@pytest.mark.parametrize(
    ("address", "environment", "warned"),
    [
        ("db.example.com:5432/rag?ssl=require", {}, True),
        ("db.example.com:5432/rag?ssl=verify-ca", {}, True),
        ("db.example.com:5432/rag", {}, True),
        ("db.example.com:5432/rag", {"PGSSLMODE": "require"}, True),
        ("db.example.com:5432/rag?ssl=verify-full", {}, False),
        ("db.example.com:5432/rag", {"PGSSLMODE": "verify-full"}, False),
        ("127.0.0.1:15433/rag", {}, False),
        ("[::1]:15433/rag", {}, False),
        ("localhost/rag", {}, False),
        ("host.docker.internal:15433/rag", {}, False),
        ("/rag", {}, False),
        # The driver has other ways to choose a host.
        ("/rag", {"PGHOST": "db.example.com"}, True),
        ("localhost/rag?host=db.example.com", {}, True),
        ("/rag?host=db.example.com:5432&host=db2.example.com:5432", {}, True),
        ("/rag?host=localhost:5432&host=db2.example.com:5432", {}, True),
        ("/rag?host=localhost:5432&host=127.0.0.1:5433", {}, False),
        ("/rag?host=localhost:15433", {}, False),
        ("/rag?host=/var/run/postgresql", {}, False),
    ],
)
def should_warn_about_a_remote_server_it_does_not_verify(
    address, environment, warned, monkeypatch, caplog
):
    for name in ("PGHOST", "PGSSLMODE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    with caplog.at_level(logging.WARNING, logger=database.logger.name):
        database._warn_about_unverified_server(
            f"postgresql+asyncpg://someone:confidential@{address}"
        )

    assert ("is not verified" in caplog.text) is warned
    assert "confidential" not in caplog.text


async def should_look_at_the_configured_server_when_it_starts(monkeypatch, caplog):
    class Unreachable:
        def connect(self):
            raise ConnectionRefusedError

    url = "postgresql+asyncpg://someone:confidential@db.example.com/rag?ssl=require"
    rag = database.settings.rag.model_copy(update={"DB_URL": url})
    monkeypatch.setattr(database, "settings", SimpleNamespace(rag=rag))
    monkeypatch.setattr(database, "_async_engine", Unreachable())

    with (
        caplog.at_level(logging.WARNING, logger=database.logger.name),
        pytest.raises(ConnectionRefusedError),
    ):
        await database.init_db()

    assert "is not verified (ssl=require)" in caplog.text
