"""Images and voice notes are recognised by extension and checked by content."""

from pathlib import Path

import pytest

from app.adapters.parsing.media import get_media_format
from app.services.rag.models import MediaType
from app.utils.error import UnsupportedDocumentError

FIXTURES = Path(__file__).resolve().parents[5] / "docs/fixtures"


@pytest.mark.parametrize(
    ("filename", "media_type", "mime_type"),
    [
        ("campsite.png", MediaType.IMAGE, "image/png"),
        ("water-advice.wav", MediaType.AUDIO, "audio/wav"),
    ],
)
def should_accept_the_sample_files(filename, media_type, mime_type):
    media = get_media_format(filename)

    assert media is not None
    assert (media.media_type, media.mime_type) == (media_type, mime_type)
    media.require_signature((FIXTURES / filename).read_bytes())


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("photo.JPG", b"\xff\xd8\xff\xe0"),
        ("photo.jpeg", b"\xff\xd8\xff\xe1"),
        # The size in a RIFF header can hold any byte, a line feed included.
        ("note.wav", b"RIFF\n\n\n\nWAVEfmt "),
        ("note.mp3", b"ID3\x04"),
        ("note.mp3", b"\xff\xfb\x90"),
    ],
)
def should_accept_the_first_bytes_of_each_format(filename, content):
    media = get_media_format(filename)

    assert media is not None
    media.require_signature(content)


@pytest.mark.parametrize("filename", ["guide.md", "photo.gif", "png", ""])
def should_leave_other_files_to_the_other_extractors(filename):
    assert get_media_format(filename) is None


@pytest.mark.parametrize("content", [b"", b"# Markdown", b"\xff\xd8\xff"])
def should_refuse_content_that_does_not_match_the_extension(content):
    media = get_media_format("photo.png")

    assert media is not None
    with pytest.raises(UnsupportedDocumentError):
        media.require_signature(content)
