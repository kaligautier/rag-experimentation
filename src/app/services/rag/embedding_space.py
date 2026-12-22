"""What the stored vectors were computed with, recorded with each document."""

from app.config.settings import settings


def current_embedding_space() -> dict[str, str]:
    """The settings that decide what a chunk's vector means."""
    return {
        "embedding_model": settings.rag.EMBEDDING_MODEL,
        "embedding_document_prefix": settings.rag.EMBEDDING_DOCUMENT_PREFIX,
    }


def was_embedded_with_current_settings(metadata: dict) -> bool:
    """Whether a stored document can be reused without embedding it again."""
    return current_embedding_space().items() <= metadata.items()
