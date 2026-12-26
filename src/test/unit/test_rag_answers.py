"""The API gives dates that a client in any time zone reads correctly."""

from datetime import datetime
from uuid import UUID

from app.models.rag import DocumentSummary
from app.services.rag.models import Document


def should_name_the_time_zone_of_the_stored_dates():
    document = Document(
        id=UUID(int=1),
        title="Guide",
        uri="guide.md",
        mime_type="text/markdown",
        content_hash="0",
        created_at=datetime(2026, 1, 1, 10),
    )

    answer = DocumentSummary.model_validate(document).model_dump(mode="json")

    assert answer["created_at"] == "2026-01-01T10:00:00Z"
