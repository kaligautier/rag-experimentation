"""Text extractors for Markdown documents."""

import logging

from app.ports.rag import TextExtractorPort
from app.services.rag.document_source import is_markdown
from app.utils.error import UnsupportedDocumentError

logger = logging.getLogger(__name__)


class MarkdownExtractor(TextExtractorPort):
    """Extract text from Markdown files."""

    # Browsers and curl commonly label .md uploads as text/plain.
    supported_mimes = ("text/markdown", "text/x-markdown", "text/plain")

    async def extract(self, content: bytes) -> str:
        r"""Decode UTF-8 Markdown without its byte-order mark, one ``\n`` per line end.

        Windows ends its lines with ``\r\n``: a blank line would hold a character, and
        the chunker would recognise neither the paragraphs nor the tables.
        """
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as e:
            raise UnsupportedDocumentError(
                "Markdown document must be valid UTF-8",
                details={"reason": e.reason, "offset": e.start},
            ) from e
        if "\0" in text:
            # Valid UTF-8, but PostgreSQL cannot store it. UTF-16 is the usual cause.
            raise UnsupportedDocumentError(
                "Markdown document must not contain null characters; save it as UTF-8",
                details={"offset": text.index("\0")},
            )
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        logger.info("Extracted markdown: %s chars", len(text))
        return text


def get_extractor(mime_type: str, filename: str) -> MarkdownExtractor:
    """Get the Markdown extractor, the only supported format."""
    if mime_type not in MarkdownExtractor.supported_mimes:
        raise UnsupportedDocumentError(
            f"Unsupported MIME type: {mime_type}. Only Markdown (.md) is supported.",
            details={"mime_type": mime_type},
        )
    if not is_markdown(filename):
        raise UnsupportedDocumentError(
            f"Unsupported file type: {filename}. "
            "Only Markdown (.md) files are supported.",
            details={"filename": filename},
        )
    return MarkdownExtractor()
