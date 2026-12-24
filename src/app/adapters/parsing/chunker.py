"""Heading-based parent contexts with bounded, searchable Markdown leaves."""

import logging
import re
from dataclasses import dataclass, field
from functools import cache
from uuid import UUID

from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.core.schema import Document, MetadataMode
from llama_index.core.utils import get_tokenizer

from app.config.settings import settings
from app.ports.rag import TextChunkerPort
from app.services.rag.models import ChunkHierarchy, ChunkMetadata, ParsedChunk
from app.utils.error import DocumentLimitError

logger = logging.getLogger(__name__)


@dataclass
class _Section:
    own_text: str
    metadata: ChunkMetadata
    has_body: bool
    children: list["_Section"] = field(default_factory=list)

    @property
    def level(self) -> int:
        """The depth of its heading; the text before any heading has none."""
        return self.metadata.header_level or 0

    @property
    def content(self) -> str:
        return "\n\n".join([self.own_text, *(c.content for c in self.children)])

    def prune(self) -> bool:
        """Drop the headings without any text below, and say if this one remains."""
        self.children = [child for child in self.children if child.prune()]
        return self.has_body or bool(self.children)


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
        self.parser = MarkdownNodeParser()
        self.tokenizer = get_tokenizer()

    async def split(self, text: str) -> list[ParsedChunk]:
        """Return pre-order chunks with explicit parent and child identifiers."""
        chunks = [
            chunk
            for root in self._read_sections(text)
            if root.prune()
            for chunk in self._emit(root, parent_id=None, level=0)
        ]
        logger.info(
            "Split Markdown into %s nodes (%s leaves)",
            len(chunks),
            sum(chunk.is_leaf for chunk in chunks),
        )
        return chunks

    def _read_sections(self, text: str) -> list[_Section]:
        """Nest each section under the closest heading of a higher level."""
        roots: list[_Section] = []
        ancestors: list[_Section] = []
        for node in self.parser.get_nodes_from_documents([Document(text=text)]):
            content = node.get_content(metadata_mode=MetadataMode.NONE).strip()
            if not content:
                continue
            first_line, _, body = content.partition("\n")
            heading = re.match(r"^(#+)\s+(.+)$", first_line)
            metadata = ChunkMetadata(
                header_path=node.metadata.get("header_path", "/"),
                section_title=heading.group(2).strip() if heading else None,
                header_level=len(heading.group(1)) if heading else None,
            )
            section = _Section(
                content, metadata, has_body=bool(body.strip()) or not heading
            )
            while ancestors and ancestors[-1].level >= section.level:
                ancestors.pop()
            (ancestors[-1].children if ancestors else roots).append(section)
            if heading:
                ancestors.append(section)
        return roots

    def _emit(
        self, section: _Section, parent_id: UUID | None, level: int
    ) -> list[ParsedChunk]:
        """Turn a section and everything below it into linked chunks."""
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
        children = section.children
        if children and section.has_body:
            # Parent introductions also need a searchable vector of their own.
            introduction = _Section(section.own_text, section.metadata, has_body=True)
            children = [introduction, *children]
        elif not children and node.hierarchy.token_count > self.chunk_size:
            children = self._divide(section)

        descendants = []
        for child in children:
            subtree = self._emit(child, parent_id=node.id, level=level + 1)
            node.hierarchy.child_ids.append(subtree[0].id)
            descendants.extend(subtree)
        return [node, *descendants]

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
        splitter = SentenceSplitter(
            chunk_size=budget,
            chunk_overlap=min(self.chunk_overlap, budget - 1),
            tokenizer=self.tokenizer,
        )
        try:
            parts = splitter.split_text(body)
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
        return [
            _Section(heading + part, section.metadata, has_body=True) for part in parts
        ]


@cache
def get_chunker() -> HierarchicalChunker:
    """The chunker configured from settings, shared by the whole process."""
    return HierarchicalChunker()
