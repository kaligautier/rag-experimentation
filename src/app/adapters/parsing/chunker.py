"""Heading-based parent contexts with bounded, searchable Markdown leaves."""

import asyncio
import logging
import re
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cache
from uuid import UUID

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.utils import get_tokenizer

from app.config.settings import settings
from app.ports.rag import TextChunkerPort
from app.services.rag.models import ChunkHierarchy, ChunkMetadata, ParsedChunk
from app.utils.error import DocumentLimitError

logger = logging.getLogger(__name__)

# Splitting is pure computation: on the event loop, one large file would stop every
# other request. One thread is enough, and NLTK loads its data without a lock.
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chunker")

# CommonMark stops at six "#", with or without a title. Deeper headings are accepted
# when they have one; the limit bounds the depth of the tree.
_HEADING = re.compile(r"(#{1,6}(?=\s|$)|#{7,12}(?=\s+\S))\s*(.*)")
# A code fence, possibly inside block quotes and list items.
_FENCE = re.compile(
    r"(?P<container>(?:[ \t]*(?:>|(?:[-*+]|\d{1,9}[.)])(?=[ \t])))*)"
    r"(?P<indent>[ \t]*)(?P<marks>`{3,}|~{3,})(?P<info>.*)"
)


@dataclass(frozen=True)
class _Fence:
    """An open code block, whose lines are never headings."""

    marks: str
    quoted: bool
    nested: bool

    @classmethod
    def opened_by(cls, match: re.Match[str]) -> "_Fence | None":
        """Backticks after the opening ones make it inline code, not a block."""
        marks, container = match["marks"], match["container"]
        if marks[0] == "`" and "`" in match["info"]:
            return None
        return cls(
            marks=marks,
            quoted=">" in container,
            nested=bool(container) or len(match["indent"].expandtabs(4)) >= 4,
        )

    def is_closed_by(self, match: re.Match[str]) -> bool:
        """The same character, at least as many times, and nothing else."""
        container = match["container"]
        return (
            match["marks"].startswith(self.marks)
            and not match["info"].strip()
            and not container.strip(" \t>")
            and (">" in container) == self.quoted
        )

    def is_left_by(self, line: str, is_heading: bool) -> bool:
        """The end of a quote or of a list item also ends the block it holds."""
        if self.quoted:
            return not line.lstrip().startswith(">")
        return self.nested and is_heading


def _read_headings(lines: Iterable[str]) -> Iterator[tuple[str, re.Match[str] | None]]:
    """Give each line with its heading, if it is one outside any code block."""
    fence: _Fence | None = None
    for line in lines:
        heading = _HEADING.match(line)
        if fence and fence.is_left_by(line, heading is not None):
            fence = None
        marks = _FENCE.match(line)
        if fence:
            if marks and fence.is_closed_by(marks):
                fence = None
            yield line, None
            continue
        if marks:
            fence = _Fence.opened_by(marks)
        yield line, heading


def _cut_at_headings(text: str) -> Iterator[tuple[re.Match[str] | None, str]]:
    """Give each heading with the text up to the next one."""
    current: re.Match[str] | None = None
    lines: list[str] = []
    for line, heading in _read_headings(text.split("\n")):
        if heading:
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

    @property
    def size(self) -> int:
        """How many sections it holds, itself included."""
        return 1 + sum(child.size for child in self.children)

    def prune(self) -> bool:
        """Drop the headings without any text below, and say if this one remains."""
        self.children = [child for child in self.children if child.prune()]
        return self.has_body or bool(self.children)


def _read_section(
    heading: re.Match[str] | None, content: str, ancestors: list[_Section]
) -> _Section:
    """Describe a section by its own heading and the titles above it."""
    titles = [
        ancestor.metadata.section_title
        for ancestor in ancestors
        if ancestor.metadata.section_title
    ]
    metadata = ChunkMetadata(
        header_path=f"/{'/'.join(titles)}/" if titles else "/",
        section_title=(heading[2].strip() or None) if heading else None,
        header_level=len(heading[1]) if heading else None,
    )
    body = content.partition("\n")[2] if heading else content
    return _Section(content, metadata, has_body=bool(body.strip()))


class HierarchicalChunker(TextChunkerPort):
    """Build a heading tree; split only oversized leaves with LlamaIndex."""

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
        roots = [root for root in self._read_sections(text) if root.prune()]
        # Each section is at least one chunk: refuse before counting any token.
        _require_chunk_count(sum(root.size for root in roots), max_chunks)
        chunks: list[ParsedChunk] = []
        for root in roots:
            self._emit(root, None, 0, chunks, max_chunks)
        return chunks

    def _read_sections(self, text: str) -> list[_Section]:
        """Nest each section under the closest heading of a higher level."""
        roots: list[_Section] = []
        ancestors: list[_Section] = []
        for heading, content in _cut_at_headings(text):
            if not content:
                continue
            level = len(heading[1]) if heading else 0
            while ancestors and ancestors[-1].level >= level:
                ancestors.pop()
            section = _read_section(heading, content, ancestors)
            (ancestors[-1].children if ancestors else roots).append(section)
            if heading:
                ancestors.append(section)
        return roots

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
            children = self._divide(section)

        for child in children:
            node.hierarchy.child_ids.append(
                self._emit(child, node.id, level + 1, chunks, max_chunks)
            )
        return node.id

    def _divide(self, section: _Section) -> list[_Section]:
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
            parts = [heading + part for part in self._cut(body, budget, heading_tokens)]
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

    def _cut(self, body: str, budget: int, heading_tokens: int) -> list[str]:
        """Split a text into parts of about this many tokens."""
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
