"""Where the original file of a document is stored, and how a change to it is undone."""

import asyncio
from collections.abc import AsyncGenerator, Coroutine
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from uuid import UUID

from app.ports.rag import ObjectStoragePort
from app.services.rag.models import Document
from app.utils.error import (
    ConfigurationError,
    InvalidInputError,
    UnsafeStoragePathError,
)

# The limit of the usual file systems, and the widths of the columns.
MAX_FILENAME_BYTES = 255
MAX_TITLE_LENGTH = 500
MAX_URI_LENGTH = 1000


def is_markdown(filename: str) -> bool:
    """Whether the name has the extension of the only supported text format."""
    return filename.lower().endswith((".md", ".markdown"))


def validate_filename(filename: str) -> str:
    """Accept a plain filename only, never a path from an external caller."""
    if not filename:
        return ""
    if (
        filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or "\x00" in filename
        or Path(filename).name != filename
    ):
        raise UnsafeStoragePathError("Uploaded filename must not contain a path")
    if len(filename.encode("utf-8", "surrogatepass")) > MAX_FILENAME_BYTES:
        raise UnsafeStoragePathError(
            f"Uploaded filename must not exceed {MAX_FILENAME_BYTES} bytes",
            details={"limit_bytes": MAX_FILENAME_BYTES},
        )
    return filename


def validate_text(field: str, value: str, max_length: int) -> None:
    """Refuse what the database cannot store, before the embeddings are computed."""
    if len(value) > max_length:
        raise InvalidInputError(
            f"The {field} must not exceed {max_length} characters",
            details={"field": field, "limit_characters": max_length},
        )
    try:
        storable = b"\0" not in value.encode("utf-8")
    except UnicodeEncodeError:  # Half of a surrogate pair.
        storable = False
    if not storable:
        raise InvalidInputError(
            f"The {field} contains characters that cannot be stored",
            details={"field": field},
        )


def source_key(document_id: UUID, content_hash: str, filename: str = "") -> str:
    """Build a storage key: ``{document_id}/{content_hash}[/{filename}]``."""
    key = f"{document_id}/{content_hash}"
    return f"{key}/{validate_filename(filename)}" if filename else key


def source_filename(key: str) -> str:
    """Read the filename back from a storage key; the oldest keys have none."""
    return key.partition("/")[2].partition("/")[2]


def stored_source_key(document: Document) -> str:
    """Read where the source is, and refuse a key outside the document's own folder.

    A document without a key needs manual source reconciliation: its URI is never a
    filesystem authority.
    """
    key = document.storage_key
    if key is None:
        raise ConfigurationError(
            "Document source cannot be identified; reconcile its source key",
            details={"document_id": str(document.id)},
        )
    folder = source_key(document.id, document.content_hash)
    if key == folder or (
        key.startswith(f"{folder}/")
        and validate_filename(key.removeprefix(f"{folder}/"))
    ):
        return key
    raise ConfigurationError("Document source key is invalid")


@asynccontextmanager
async def changing_source(
    storage: ObjectStoragePort, key: str, content: bytes | None, *, max_bytes: int
) -> AsyncGenerator[None]:
    """Replace a source, or delete it when ``content`` is None, for one transaction.

    Commit inside the block: an exception or a cancellation there restores the
    previous source, or removes a new one. This is local compensation, not
    crash/distributed atomicity: failed restoration or an ambiguous database commit
    needs manual recovery. A failing restoration is propagated, chained to the
    original failure.
    """
    try:
        original = await storage.get(key, max_bytes=max_bytes)
    except FileNotFoundError:
        original = None

    if original == content:
        # Same-hash force indexing does not need to rewrite unchanged bytes.
        yield
        return

    try:
        await _write(storage, key, content)
        yield
    except BaseException:
        await _finish(_write(storage, key, original))
        raise


async def _write(storage: ObjectStoragePort, key: str, content: bytes | None) -> None:
    """Bring the source to this content; None means that there is no source."""
    if content is not None:
        await storage.put(key, content)
        return
    with suppress(FileNotFoundError):
        await storage.delete(key)


async def _finish(cleanup: Coroutine[None, None, None]) -> None:
    """Wait for the cleanup even if a second cancellation arrives.

    It must never go on in the background after the session is closed.
    """
    task = asyncio.create_task(cleanup)
    while not task.done():
        with suppress(asyncio.CancelledError):
            await asyncio.shield(task)
    task.result()
