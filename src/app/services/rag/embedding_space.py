"""What the stored vectors were computed with, recorded with each document."""

from app.config.settings import settings


def current_embedding_space() -> dict[str, str]:
    """The settings that decide what a chunk's vector means."""
    rag = settings.rag
    return {
        "embedding_provider": rag.EMBEDDING_PROVIDER,
        "embedding_model": rag.EMBEDDING_MODEL,
        # Vertex AI uses task types and ignores the prefix.
        "embedding_document_prefix": (
            rag.EMBEDDING_DOCUMENT_PREFIX if rag.EMBEDDING_PROVIDER == "litellm" else ""
        ),
    }


def was_embedded_with_current_settings(metadata: dict) -> bool:
    """Whether a stored document can be reused without embedding it again.

    Documents indexed before these fields existed came from Vertex AI, without a
    prefix. A missing model is unknown: it is assumed to be the current one.
    """
    current = current_embedding_space()
    legacy = {
        "embedding_provider": "vertex",
        "embedding_model": current["embedding_model"],
        "embedding_document_prefix": "",
    }
    return all(
        metadata.get(field, legacy[field]) == value for field, value in current.items()
    )
