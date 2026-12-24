"""Stable section labels for RAG evaluation, derived from Markdown headings.

Chunk and document UUIDs change on every reindex, so gold labels are expressed
as heading paths instead: ``[Document title > Section > Subsection]``. The
chunker stores the ancestors in ``metadata.header_path`` and the heading text in
``metadata.section_title``; both survive re-chunking as long as headings do.

Labels are bracketed so a section never matches as a prefix of a longer title,
and must not contain commas because Promptfoo splits templated ``contains-any``
values on commas.
"""

import re
from collections.abc import Iterable, Mapping

SEPARATOR = " > "
_HEADING = re.compile(r"^(#+)\s+(.+?)\s*$")


def _ancestors(header_path: str) -> list[str]:
    return [part for part in header_path.split("/") if part]


def section_label(parts: Iterable[str]) -> str:
    """Render heading parts as a bracketed label."""
    return f"[{SEPARATOR.join(parts)}]"


def chunk_section_parts(metadata: Mapping[str, object]) -> list[str]:
    """Return the heading path of one chunk, from its stored metadata."""
    header_path = metadata.get("header_path")
    parts = _ancestors(header_path if isinstance(header_path, str) else "/")
    title = metadata.get("section_title")
    if isinstance(title, str) and title.strip():
        parts.append(title.strip())
    return parts


def covered_section_labels(content: str, metadata: Mapping[str, object]) -> list[str]:
    """Labels of the chunk's own section and every heading nested in its content.

    A hierarchical search can promote leaves into their parent section; the
    parent's content then covers its children, which are listed too.
    """
    return _covered_labels(
        content, chunk_section_parts(metadata), metadata.get("header_level")
    )


def passage_section_labels(content: str, section: str | None) -> list[str]:
    """The same labels, from a passage of the agent's ``search_documents`` tool.

    ``section`` is the stored heading path followed by the section's own title.
    """
    return _covered_labels(content, *_passage_section(content, section))


def passage_for_judge(content: str, section: str | None) -> str:
    """Passage as the judge reads it: its heading path, then its text.

    The agent sees each hit's section; without it a judge reads "17 refuges"
    without knowing which trail the section is about.
    """
    parts, _ = _passage_section(content, section)
    return f"{section_label(parts)}\n{content}" if parts else content


def _passage_section(content: str, section: str | None) -> tuple[list[str], int | None]:
    """Heading path and heading level of a passage, like those of its stored chunk.

    The passage carries no heading level, but a chunk that has a heading starts with
    it. A first line that is not the section's title is not that heading: a split code
    block can start with "# comment". The heading also gives the section's own title,
    which stays whole when it holds a slash.
    """
    path = section or ""
    heading = _HEADING.match(content.partition("\n")[0])
    title = heading.group(2).strip() if heading else ""
    if not heading or not path.endswith(title):
        return _ancestors(path), None
    parts = _ancestors(path.removesuffix(title))
    return [*parts, title] if title else parts, len(heading.group(1))


def _covered_labels(content: str, own: list[str], own_level: object) -> list[str]:
    labels = [section_label(own)] if own else []
    stack: list[tuple[int, str]] = []
    base = own
    first_heading_seen = False
    for line in content.splitlines():
        match = _HEADING.match(line)
        if not match:
            continue
        level, title = len(match.group(1)), match.group(2)
        if not first_heading_seen and isinstance(own_level, int) and level == own_level:
            # The first heading is the chunk's own section, already labelled.
            first_heading_seen = True
            continue
        first_heading_seen = True
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        label = section_label([*base, *(part for _, part in stack)])
        if label not in labels:
            labels.append(label)
    return labels
