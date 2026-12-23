"""What the stored vectors were computed with, recorded with each document."""

from app.config.settings import RagSettings


def embedding_space(config: RagSettings) -> dict[str, str]:
    """The settings that decide what a chunk's vector means."""
    return {
        "embedding_model": config.EMBEDDING_MODEL,
        "embedding_document_prefix": config.EMBEDDING_DOCUMENT_PREFIX,
    }


def was_embedded_with(config: RagSettings, metadata: dict) -> bool:
    """Whether a stored document can be reused without embedding it again."""
    return embedding_space(config).items() <= metadata.items()
