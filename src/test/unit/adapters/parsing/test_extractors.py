"""Only UTF-8 Markdown is accepted, and its text is the same from any system."""

import pytest

from app.adapters.parsing.chunker import HierarchicalChunker
from app.adapters.parsing.extractors import MarkdownExtractor, get_extractor
from app.utils.error import UnsupportedDocumentError


@pytest.mark.parametrize(
    "mime_type", ["text/markdown", "text/x-markdown", "text/plain"]
)
def should_return_the_markdown_extractor_for_markdown_files(mime_type):
    extractor = get_extractor(mime_type, "Guide.MD")

    assert isinstance(extractor, MarkdownExtractor)


@pytest.mark.parametrize(
    ("mime_type", "filename", "detail"),
    [
        ("application/pdf", "guide.pdf", "mime_type"),
        ("text/markdown", "guide.txt", "filename"),
        ("text/plain", "guide", "filename"),
    ],
)
def should_reject_non_markdown_documents(mime_type, filename, detail):
    with pytest.raises(UnsupportedDocumentError) as caught:
        get_extractor(mime_type, filename)
    assert 400 <= caught.value.status_code < 500
    assert detail in caught.value.details


async def should_decode_utf8_and_drop_the_byte_order_mark():
    text = await MarkdownExtractor().extract("\ufeff# Titre\n\nCorps".encode())

    assert text == "# Titre\n\nCorps"


@pytest.mark.parametrize("line_end", ["\r\n", "\r"])
async def should_end_every_line_like_the_chunker_expects(line_end):
    text = "# Titre\n\nPremier.\n\n| a | b |\n| - | - |\n| 1 | 2 |\n"

    content = text.replace("\n", line_end).encode()

    assert await MarkdownExtractor().extract(content) == text


async def should_cut_a_windows_table_between_two_rows_with_its_header():
    header = "| Refuge | Places |\n| --- | --- |"
    rows = [f"| Refuge {number} | {number} |" for number in range(60)]
    content = "\r\n".join(["# Refuges", "", *header.split("\n"), *rows]).encode()
    text = await MarkdownExtractor().extract(content)

    chunks = await HierarchicalChunker(chunk_size=128, chunk_overlap=0).split(text)

    leaves = [chunk.content for chunk in chunks if chunk.is_leaf]
    assert len(leaves) > 1
    assert all(header in leaf for leaf in leaves)
    kept = [line for leaf in leaves for line in leaf.split("\n") if "| Refuge " in line]
    assert [line for line in kept if line not in header] == rows


async def should_reject_invalid_utf8():
    with pytest.raises(UnsupportedDocumentError) as caught:
        await MarkdownExtractor().extract(b"# Titre\n\n\xff\xfe")
    assert caught.value.details["offset"] == 9


async def should_reject_the_null_characters_that_postgresql_cannot_store():
    content = "# Titre".encode("utf-16-le")

    with pytest.raises(UnsupportedDocumentError, match="null characters") as caught:
        await MarkdownExtractor().extract(content)

    assert caught.value.details == {"offset": 1}
