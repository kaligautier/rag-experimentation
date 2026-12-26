"""What the engine writes in the logs, and the versions of pgvector it accepts."""

import logging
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
