"""What the stored vectors were computed with, recorded with each document."""

from app.config.settings import RagSettings
from app.services.rag.models import Document


def embedding_space(config: RagSettings) -> dict[str, str]:
    """The document fields that decide what the vectors of its chunks mean."""
    return {
        "embedding_model": config.EMBEDDING_MODEL,
        "embedding_document_prefix": config.EMBEDDING_DOCUMENT_PREFIX,
    }


def was_embedded_with(config: RagSettings, document: Document) -> bool:
    """Whether a stored document can be reused without embedding it again."""
    return all(
        getattr(document, field) == value
        for field, value in embedding_space(config).items()
    )
