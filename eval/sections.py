"""Stable section labels for RAG evaluation, derived from Markdown headings.

Chunk and document UUIDs change on every reindex, so gold labels are expressed
as heading paths instead: ``[Document title > Section > Subsection]``. The
chunker stores the ancestors in ``metadata.header_path`` and the heading text in
``metadata.section_title``; both survive re-chunking as long as headings do.

Labels are bracketed so a section never matches as a prefix of a longer title,
and must not contain commas because Promptfoo splits templated ``contains-any``
values on commas.

The stored path joins the titles with "/", so nothing tells "CI/CD" from "CI" above
"CD". Every slash is read as a separator, in a gold label too: ``[Guide > CI > CD]``.
"""

from collections.abc import Iterable, Mapping
from itertools import islice

from app.adapters.parsing.blocks import HEADING, number_code_blocks

SEPARATOR = " > "


def _titles(path: str) -> list[str]:
    return [title for part in path.split("/") if (title := part.strip())]


def section_label(parts: Iterable[str]) -> str:
    """Render heading parts as a bracketed label."""
    return f"[{SEPARATOR.join(parts)}]"


def chunk_section_parts(metadata: Mapping[str, object]) -> list[str]:
    """Return the heading path of one chunk, from its stored metadata."""
    path = metadata.get("header_path"), metadata.get("section_title")
    return _titles("/".join(titles for titles in path if isinstance(titles, str)))


def covered_section_labels(content: str, metadata: Mapping[str, object]) -> list[str]:
    """Labels of the chunk's own section and every heading nested in its content.

    A hierarchical search can promote leaves into their parent section; the
    parent's content then covers its children, which are listed too.
    """
    has_heading = isinstance(metadata.get("header_level"), int)
    return _covered_labels(content, chunk_section_parts(metadata), has_heading)


def passage_section_labels(content: str, section: str | None) -> list[str]:
    """The same labels, from a passage of the agent's ``search_documents`` tool.

    ``section`` is the stored heading path followed by the section's own title. The
    passage does not say if it has a heading, but it then starts with it. A first line
    that is not the section's title is something else: a split code block can start
    with "# comment".
    """
    path = section or ""
    heading = HEADING.match(content.partition("\n")[0])
    has_heading = heading is not None and path.endswith(heading[2].strip())
    return _covered_labels(content, _titles(path), has_heading)


def passage_for_judge(content: str, section: str | None) -> str:
    """Passage as the judge reads it: its heading path, then its text.

    The agent sees each hit's section; without it a judge reads "17 refuges"
    without knowing which trail the section is about.
    """
    parts = _titles(section or "")
    return f"{section_label(parts)}\n{content}" if parts else content


def _covered_labels(content: str, own: list[str], has_heading: bool) -> list[str]:
    """The section's label, then one per heading below its own, code blocks excepted.

    Only a section that has a heading holds others: the chunker puts nothing below the
    text that comes before the first one.
    """
    labels = [section_label(own)] if own else []
    if not has_heading:
        return labels
    stack: list[tuple[int, list[str]]] = []
    below = islice(number_code_blocks(content.split("\n")), 1, None)
    for line, code_block in below:
        heading = HEADING.match(line) if code_block is None else None
        if heading is None:
            continue
        level = len(heading[1])
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, _titles(heading[2])))
        parts = [*own, *(title for _, titles in stack for title in titles)]
        label = section_label(parts)
        if parts and label not in labels:
            labels.append(label)
    return labels
