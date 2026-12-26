"""A source is only read, written or deleted below its document's own key."""

from uuid import uuid4

import pytest

from app.services.rag.document_source import (
    changing_source,
    source_filename,
    source_key,
    stored_source_key,
    validate_filename,
    validate_text,
)
from app.services.rag.models import Document
from app.utils.error import (
    ConfigurationError,
    InvalidInputError,
    UnsafeStoragePathError,
)


def document() -> Document:
    return Document(
        title="Guide",
        uri="guide.md",
        mime_type="text/markdown",
        content_hash="content-hash",
    )


@pytest.mark.parametrize("filename", ["guide.md", ""])
def should_read_the_filename_back_from_the_key(filename):
    key = source_key(uuid4(), "content-hash", filename)

    assert source_filename(key) == filename


@pytest.mark.parametrize(
    "filename",
    [
        "../outside.md",
        "../../../../tmp/outside.md",
        "nested/document.md",
        r"nested\document.md",
        "..",
        "nul\x00.md",
    ],
)
def should_reject_path_components_in_uploaded_filenames(filename):
    with pytest.raises(ValueError, match="filename"):
        source_key(uuid4(), "content-hash", filename)


def should_limit_the_filename_to_what_a_file_system_accepts():
    longest = "é" * 126 + ".md"

    assert validate_filename(longest) == longest
    with pytest.raises(UnsafeStoragePathError, match="255 bytes"):
        validate_filename(f"é{longest}")


@pytest.mark.parametrize("value", ["a\0b", "half " + chr(0xD83D), "too long"])
def should_refuse_a_text_that_the_database_cannot_store(value):
    with pytest.raises(InvalidInputError) as caught:
        validate_text("title", value, max_length=7)

    assert caught.value.details["field"] == "title"
    assert value not in str(caught.value)
    validate_text("title", "Été", max_length=7)


@pytest.mark.parametrize("suffix", ["", "/guide.md"])
def should_trust_a_stored_key_of_the_same_document(suffix):
    stored = document()
    key = f"{stored.id}/content-hash{suffix}"
    stored.storage_key = key

    assert stored_source_key(stored) == key


@pytest.mark.parametrize(
    ("suffix", "error"),
    [
        ("/", ConfigurationError),
        ("-other/guide.md", ConfigurationError),
        ("/../guide.md", UnsafeStoragePathError),
    ],
)
def should_refuse_a_stored_key_outside_the_document(suffix, error):
    stored = document()
    stored.storage_key = f"{stored.id}/content-hash{suffix}"

    with pytest.raises(error):
        stored_source_key(stored)


def should_refuse_a_document_without_a_key():
    with pytest.raises(ConfigurationError, match="cannot be identified"):
        stored_source_key(document())


class MemoryStorage:
    def __init__(self, **objects: bytes):
        self.objects = objects
        self.writes = 0

    async def get(self, key, *, max_bytes=None):
        if key not in self.objects:
            raise FileNotFoundError(key)
        return self.objects[key]

    async def put(self, key, content):
        self.writes += 1
        self.objects[key] = content

    async def delete(self, key):
        if key not in self.objects:
            raise FileNotFoundError(key)
        del self.objects[key]


@pytest.mark.parametrize(
    ("before", "content", "during"),
    [
        ({}, b"new", {"key": b"new"}),
        ({"key": b"old"}, b"new", {"key": b"new"}),
        ({"key": b"old"}, None, {}),
        ({}, None, {}),
    ],
)
async def should_keep_the_change_or_restore_the_previous_source(
    before, content, during
):
    storage = MemoryStorage(**before)
    change = changing_source(storage, "key", content, max_bytes=10)
    with pytest.raises(RuntimeError, match="Commit failed"):
        async with change:
            assert storage.objects == during
            raise RuntimeError("Commit failed")
    assert storage.objects == before

    async with changing_source(storage, "key", content, max_bytes=10):
        pass
    assert storage.objects == during


async def should_not_rewrite_an_unchanged_source():
    storage = MemoryStorage(key=b"same")

    async with changing_source(storage, "key", b"same", max_bytes=10):
        pass

    assert storage.writes == 0
