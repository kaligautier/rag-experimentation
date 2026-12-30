"""Heading-based parent contexts with bounded, searchable Markdown leaves."""

import asyncio
import logging
import re
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cache
from typing import NamedTuple
from uuid import UUID

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.utils import get_tokenizer

from app.adapters.parsing.blocks import (
    HEADING,
    Block,
    BlockKind,
    number_code_blocks,
    read_blocks,
)
from app.config.settings import settings
from app.ports.rag import TextChunkerPort
from app.services.rag.models import ChunkHierarchy, ChunkMetadata, ParsedChunk
from app.utils.error import DocumentLimitError

logger = logging.getLogger(__name__)

# Splitting is pure computation: on the event loop, one large file would stop every
# other request. One thread is enough, and NLTK loads its data without a lock.
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chunker")

# Each chunk repeats its heading and holds the titles above it: a long one above many
# short sections would fill the memory. In characters, because one token can stand for
# more than a hundred spaces.
MAX_HEADINGS_LENGTH = 2000

# Stops the cutting of a section when that many parts are far above what the document
# may still hold.
_RequireRoom = Callable[[int], None]


def _cut_at_headings(text: str) -> Iterator[tuple[re.Match[str] | None, str]]:
    """Give each heading with the text up to the next one."""
    current: re.Match[str] | None = None
    lines: list[str] = []
    for line, code_block in number_code_blocks(text.split("\n")):
        if code_block is None and (heading := HEADING.match(line)):
            yield current, "\n".join(lines).strip()
            current, lines = heading, []
        lines.append(line)
    yield current, "\n".join(lines).strip()


@dataclass
class _Section:
    own_text: str
    metadata: ChunkMetadata
    has_body: bool
    children: list["_Section"] = field(default_factory=list)
    # A part of a longer section already has its final size.
    is_part: bool = False

    @property
    def level(self) -> int:
        """The depth of its heading; the text before any heading has none."""
        return self.metadata.header_level or 0

    @property
    def content(self) -> str:
        return "\n\n".join([self.own_text, *(c.content for c in self.children)])


def _read_section(
    heading: re.Match[str] | None, content: str, ancestors: list[_Section]
) -> _Section:
    """Describe a section by its own heading and the titles above it."""
    title = heading[2].strip() if heading else ""
    titles = [
        ancestor.metadata.section_title
        for ancestor in ancestors
        if ancestor.metadata.section_title
    ]
    # The whole line, not the title: an oversized section repeats its spaces too.
    length = sum(map(len, titles)) + (len(heading[0]) if heading else 0)
    if length > MAX_HEADINGS_LENGTH:
        raise DocumentLimitError(
            f"A heading and those above it exceed {MAX_HEADINGS_LENGTH} characters",
            details={
                "limit_characters": MAX_HEADINGS_LENGTH,
                "heading_characters": length,
            },
        )
    metadata = ChunkMetadata(
        header_path=f"/{'/'.join(titles)}/" if titles else "/",
        section_title=title or None,
        header_level=len(heading[1]) if heading else None,
    )
    body = content.partition("\n")[2] if heading else content
    return _Section(content, metadata, has_body=bool(body.strip()))


class _SectionTree:
    """Nest each section under the closest heading of a higher level.

    A section joins the tree when it ends: a heading without any text below never
    does, and one section too many is refused before the next one is read.
    """

    def __init__(self, max_chunks: int | None) -> None:
        self.roots: list[_Section] = []
        # The section being read and those above it, from the highest level.
        self._open: list[_Section] = []
        self._count = 0
        self._max_chunks = max_chunks

    def add(self, heading: re.Match[str] | None, content: str) -> None:
        """Start a section, which ends those of the same level or below."""
        self.close_from(len(heading[1]) if heading else 0)
        section = _read_section(heading, content, self._open)
        if heading:
            self._open.append(section)
        else:
            self._close(section)

    def close_from(self, level: int) -> None:
        """End the open sections of this level and below."""
        while self._open and self._open[-1].level >= level:
            self._close(self._open.pop())

    def _close(self, section: _Section) -> None:
        if not (section.has_body or section.children):
            return
        # Each section is at least one chunk: refuse before counting any token.
        self._count += 1
        _require_chunk_count(self._count, self._max_chunks)
        siblings = self._open[-1].children if self._open else self.roots
        siblings.append(section)


def _read_sections(text: str, max_chunks: int | None) -> list[_Section]:
    """Build the tree of the sections of a document; return the highest ones."""
    tree = _SectionTree(max_chunks)
    for heading, content in _cut_at_headings(text):
        if content:
            tree.add(heading, content)
    tree.close_from(0)
    return tree.roots


class HierarchicalChunker(TextChunkerPort):
    """Build a heading tree; cut only oversized leaves, between blocks if possible."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ):
        """Configure leaf size and overlap in tokens, excluding ancestor metadata."""
        self.chunk_size = settings.rag.CHUNK_SIZE if chunk_size is None else chunk_size
        self.chunk_overlap = (
            settings.rag.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap
        )
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Require 0 <= chunk_overlap < chunk_size")
        self.tokenizer = get_tokenizer()

    async def split(
        self, text: str, max_chunks: int | None = None
    ) -> list[ParsedChunk]:
        """Return pre-order chunks with explicit parent and child identifiers."""
        chunks = await asyncio.get_running_loop().run_in_executor(
            _EXECUTOR, self._split, text, max_chunks
        )
        logger.info(
            "Split Markdown into %s nodes (%s leaves)",
            len(chunks),
            sum(chunk.is_leaf for chunk in chunks),
        )
        return chunks

    def _split(self, text: str, max_chunks: int | None) -> list[ParsedChunk]:
        chunks: list[ParsedChunk] = []
        for root in _read_sections(text, max_chunks):
            self._emit(root, None, 0, chunks, max_chunks)
        return chunks

    def _emit(
        self,
        section: _Section,
        parent_id: UUID | None,
        level: int,
        chunks: list[ParsedChunk],
        max_chunks: int | None,
    ) -> UUID:
        """Add a section and everything below it as linked chunks; return its ID."""
        content = section.content
        node = ParsedChunk(
            content=content,
            metadata=section.metadata,
            hierarchy=ChunkHierarchy(
                parent_id=parent_id,
                level=level,
                token_count=len(self.tokenizer(content)),
            ),
        )
        chunks.append(node)
        _require_chunk_count(len(chunks), max_chunks)
        children = section.children
        if children and section.has_body:
            # Parent introductions also need a searchable vector of their own.
            introduction = _Section(section.own_text, section.metadata, has_body=True)
            children = [introduction, *children]
        elif (
            not children
            and not section.is_part
            and node.hierarchy.token_count > self.chunk_size
        ):
            # The parts can be cut again and be fewer in the end: only the chunks added
            # below count one by one. The work stops at twice the room that is left.
            children = self._divide(
                section,
                lambda parts: _require_chunk_count(
                    len(chunks) + parts // 2, max_chunks
                ),
            )

        for child in children:
            node.hierarchy.child_ids.append(
                self._emit(child, node.id, level + 1, chunks, max_chunks)
            )
        return node.id

    def _divide(self, section: _Section, require_room: _RequireRoom) -> list[_Section]:
        """Cut an oversized section into parts that each repeat its heading."""
        heading, body = "", section.own_text
        if section.level:
            first_line, _, body = body.partition("\n")
            heading = f"{first_line}\n\n"
        heading_tokens = len(self.tokenizer(heading))
        budget = self.chunk_size - heading_tokens - 1
        if budget < 1:
            raise DocumentLimitError(
                "Section heading exceeds the configured token budget",
                details={
                    "limit_tokens": self.chunk_size,
                    "heading_tokens": heading_tokens,
                },
            )
        while True:
            bodies = self._cut(body, budget, heading_tokens, require_room)
            require_room(len(bodies))
            parts = [heading + part for part in bodies]
            # The splitter adds up pieces counted one by one: once joined, they can
            # hold more tokens. A smaller budget each time guarantees an end.
            excess = max(len(self.tokenizer(part)) for part in parts) - self.chunk_size
            if excess <= 0:
                break
            budget = min(budget - excess, budget * 9 // 10)
        return [
            _Section(part, section.metadata, has_body=True, is_part=True)
            for part in parts
        ]

    def _cut(
        self, body: str, budget: int, heading_tokens: int, require_room: _RequireRoom
    ) -> list[str]:
        """Cut a section into parts of about this many tokens.

        LlamaIndex sees sentences only: it would cut a table or a code block anywhere.
        """
        if all(block.kind is BlockKind.TEXT for block in read_blocks(body)):
            return self._cut_text(body, budget, heading_tokens, require_room)

        parts: list[list[_Piece]] = []
        current: list[_Piece] = []
        introduction: list[_Piece] = []
        for block in read_blocks(body):
            room = budget - _size(introduction)
            for piece in self._cut_block(
                block, room, budget, heading_tokens, require_room
            ):
                if current and _size([*current, piece]) > budget:
                    parts.append(current)
                    require_room(len(parts))
                    fits = _size([*introduction, piece]) <= budget
                    current = introduction if fits else []
                current = [*current, piece]
                introduction = self._introduction(block, piece)
        parts.append(current)
        return ["\n\n".join(piece.text for piece in part) for part in parts]

    def _cut_block(
        self,
        block: Block,
        room: int,
        budget: int,
        heading_tokens: int,
        require_room: _RequireRoom,
    ) -> Iterator["_Piece"]:
        """Keep a block whole when a part can hold it, else fill the room it has."""
        whole = self._measure(block.text)
        if whole.size <= budget:
            yield whole
            return
        self._require_room_for(whole.size, heading_tokens, require_room)
        for part in map(self._measure, block.cut(room, self._count)):
            if part.size <= budget:
                yield part
            else:
                texts = self._cut_text(part.text, budget, heading_tokens, require_room)
                yield from map(self._measure, texts)

    def _introduction(self, block: Block, piece: "_Piece") -> list["_Piece"]:
        """What the next part repeats, like the overlap between two parts of a text.

        A short text often introduces the code or the table that follows.
        """
        is_short = piece.size <= self.chunk_overlap
        return [piece] if block.kind is BlockKind.TEXT and is_short else []

    def _measure(self, text: str) -> "_Piece":
        return _Piece(text, self._count(text))

    def _count(self, text: str) -> int:
        return len(self.tokenizer(text))

    def _require_room_for(
        self, tokens: int, heading_tokens: int, require_room: _RequireRoom
    ) -> None:
        """Refuse a text that gives too many parts, however well each one is filled.

        A part and its heading hold the chunk size at most. The budget says less: it is
        lowered when joined pieces hold more tokens than the sum of each.
        """
        require_room(tokens // max(self.chunk_size - heading_tokens, 1))

    def _cut_text(
        self, body: str, budget: int, heading_tokens: int, require_room: _RequireRoom
    ) -> list[str]:
        """Split a text between sentences, with some of the previous part repeated."""
        # The splitter gives all the parts at once, and a long overlap repeats the text
        # many times: refuse a text too long before.
        self._require_room_for(self._count(body), heading_tokens, require_room)
        try:
            if budget < 1:
                raise ValueError("No token left for the body")
            return SentenceSplitter(
                chunk_size=budget,
                chunk_overlap=min(self.chunk_overlap, budget - 1),
                tokenizer=self.tokenizer,
            ).split_text(body)
        except ValueError as e:
            # A tiny budget cannot hold a multi-token character.
            raise DocumentLimitError(
                "Section body cannot be split within the remaining token budget",
                details={
                    "limit_tokens": self.chunk_size,
                    "heading_tokens": heading_tokens,
                    "body_budget_tokens": budget,
                },
            ) from e


class _Piece(NamedTuple):
    """A block, or a part of one, with its number of tokens."""

    text: str
    size: int


def _size(pieces: list[_Piece]) -> int:
    """The tokens of these pieces once joined by blank lines."""
    return sum(piece.size for piece in pieces) + max(len(pieces) - 1, 0)


def _require_chunk_count(count: int, limit: int | None) -> None:
    if limit is not None and count > limit:
        raise DocumentLimitError(
            f"Document exceeds the maximum chunk count of {limit}",
            details={"limit_chunks": limit},
        )


@cache
def get_chunker() -> HierarchicalChunker:
    """The chunker configured from settings, shared by the whole process."""
    return HierarchicalChunker()
