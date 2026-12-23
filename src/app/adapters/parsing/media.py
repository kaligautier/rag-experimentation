"""Images and voice notes, embedded whole: they have no text to extract or split."""

import re
from dataclasses import dataclass
from pathlib import PurePath

from app.services.rag.models import MediaType
from app.utils.error import UnsupportedDocumentError


@dataclass(frozen=True)
class MediaFormat:
    """A file format that the embedding server decodes itself."""

    media_type: MediaType
    mime_type: str
    signature: re.Pattern[bytes]

    def require_signature(self, content: bytes) -> None:
        """Refuse a file whose first bytes are not those of its extension.

        The server would fail on it, and the caller would be told of a server error.
        """
        if not self.signature.match(content):
            raise UnsupportedDocumentError(
                f"The file is not valid {self.mime_type}",
                details={"mime_type": self.mime_type},
            )


_PNG = MediaFormat(MediaType.IMAGE, "image/png", re.compile(rb"\x89PNG\r\n\x1a\n"))
_JPEG = MediaFormat(MediaType.IMAGE, "image/jpeg", re.compile(rb"\xff\xd8\xff"))
_WAV = MediaFormat(
    MediaType.AUDIO, "audio/wav", re.compile(rb"RIFF.{4}WAVE", re.DOTALL)
)
# An MP3 file starts with an ID3 tag or directly with an MPEG layer III frame.
_MP3 = MediaFormat(
    MediaType.AUDIO, "audio/mpeg", re.compile(rb"ID3|\xff[\xe2\xe3\xf2\xf3\xfa\xfb]")
)

_FORMATS = {".png": _PNG, ".jpg": _JPEG, ".jpeg": _JPEG, ".wav": _WAV, ".mp3": _MP3}


def get_media_format(filename: str) -> MediaFormat | None:
    """Find the format of an image or a voice note, or None for any other file."""
    return _FORMATS.get(PurePath(filename).suffix.lower())
