"""What an index was built with, recorded with each document."""

from app.config.settings import RagSettings
from app.services.rag.document_source import source_filename
from app.services.rag.media import get_media_format
from app.services.rag.models import Document, DocumentStatus


def index_settings(
    config: RagSettings, *, is_media: bool
) -> dict[str, str | int | None]:
    """The document fields that decide what its chunks and their vectors are.

    An image or a voice note is one chunk, whatever the chunking settings.
    """
    return {
        "embedding_model": config.EMBEDDING_MODEL,
        "embedding_document_prefix": config.EMBEDDING_DOCUMENT_PREFIX,
        "chunk_size": None if is_media else config.CHUNK_SIZE,
        "chunk_overlap": None if is_media else config.CHUNK_OVERLAP,
        "chunker_version": None if is_media else config.CHUNKER_VERSION,
    }


def is_media_document(document: Document) -> bool:
    """Whether the stored original is an image or a voice note."""
    return get_media_format(source_filename(document.storage_key or "")) is not None


def is_stale(config: RagSettings, document: Document) -> bool:
    """Whether indexing the same content again would give another index.

    The oldest documents do not say how they were built: they count as stale.
    """
    expected = index_settings(config, is_media=is_media_document(document))
    return document.status != DocumentStatus.INDEXED or any(
        getattr(document, field) != value for field, value in expected.items()
    )
