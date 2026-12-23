"""Object storage adapter for persisting documents."""

import logging
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.config.settings import settings
from app.ports.rag import ObjectStoragePort
from app.utils.error import (
    ConfigurationError,
    DocumentLimitError,
    UnsafeStoragePathError,
)

logger = logging.getLogger(__name__)


class LocalFileStorageAdapter(ObjectStoragePort):
    """Local file system storage for documents."""

    def __init__(self, base_path: str):
        """Store the files below this directory, created when it is missing."""
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        logger.info("Local file storage initialized at: %s", self.base_path)

    def _get_file_path(self, key: str) -> Path:
        """Get the full file path for a storage key."""
        storage_root = self.base_path.resolve()
        file_path = (storage_root / key).resolve()
        if file_path == storage_root or not file_path.is_relative_to(storage_root):
            raise UnsafeStoragePathError(
                "Storage key escapes the configured storage root"
            )
        return file_path

    async def get(self, key: str, *, max_bytes: int | None = None) -> bytes:
        """Retrieve a file from storage.

        Args:
            key: Storage key (path-like identifier)
            max_bytes: Optional limit, enforced while reading rather than afterwards

        Returns:
            File contents as bytes

        Raises:
            FileNotFoundError: If the key doesn't exist
        """
        file_path = self._get_file_path(key)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {key}")
        if max_bytes is not None and max_bytes < 0:
            raise ValueError("max_bytes must be non-negative")
        with file_path.open("rb") as source:
            content = source.read(-1 if max_bytes is None else max_bytes + 1)
        if max_bytes is not None and len(content) > max_bytes:
            raise DocumentLimitError(
                f"Stored source exceeds the maximum backup size of {max_bytes} bytes",
                details={"limit_bytes": max_bytes},
            )
        return content

    async def put(self, key: str, content: bytes) -> str:
        """Atomically publish a complete file in storage.

        Args:
            key: Storage key (path-like identifier)
            content: File contents

        Returns:
            Storage URL/path (file:// scheme for local)
        """
        file_path = self._get_file_path(key)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = None
        try:
            # A sibling temporary file keeps the rename on the same filesystem.
            with NamedTemporaryFile(
                dir=file_path.parent, prefix=".rag-", delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(content)
            temporary_path.replace(file_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        logger.info("Stored file: %s at %s", key, file_path)
        return f"file://{file_path.absolute()}"

    async def delete(self, key: str) -> None:
        """Delete a file from storage.

        Args:
            key: Storage key to delete

        Raises:
            FileNotFoundError: If the key doesn't exist
        """
        file_path = self._get_file_path(key)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {key}")
        file_path.unlink()
        logger.info("Deleted file: %s", key)


@cache
def get_storage() -> ObjectStoragePort:
    """The storage adapter selected by RAG_STORAGE_TYPE."""
    storage_type = settings.rag.STORAGE_TYPE
    if storage_type != "local":
        raise ConfigurationError(
            "Only the local storage backend is implemented",
            details={"storage_type": storage_type},
        )
    return LocalFileStorageAdapter(settings.rag.STORAGE_PATH)
