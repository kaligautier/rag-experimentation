"""Markdown read line by line: headings, code blocks, tables and paragraphs."""

import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from enum import Enum
from itertools import groupby
from operator import itemgetter

from app.utils.error import DocumentLimitError

# What each part of a table or of a code block repeats. In characters, because one token
# can stand for more than a hundred spaces or dashes. The header of a table and its row
# of dashes count together: an aligned table can be about 4,000 characters wide.
MAX_REPEATED_LENGTH = 8000

# CommonMark stops at six "#", with or without a title. Deeper headings are accepted
# when they have one; the limit bounds the depth of the tree.
HEADING = re.compile(r"(#{1,6}(?=\s|$)|#{7,12}(?=\s+\S))\s*(.*)")
# A code fence, possibly inside block quotes and list items.
_FENCE = re.compile(
    r"(?P<container>(?:[ \t]*(?:>|(?:[-*+]|\d{1,9}[.)])(?=[ \t])))*)"
    r"(?P<indent>[ \t]*)(?P<marks>`{3,}|~{3,})(?P<info>.*)"
)
_DELIMITER_CELL = re.compile(r":?-+:?")
# What a line inside a block quote holds before its own text.
_QUOTE = " \t>"


@dataclass(frozen=True)
class _Fence:
    """The line that opens a code block, whose lines are never headings."""

    marks: str
    info: str
    # What each line of the block holds before the code: quote signs and indentation.
    margin: str
    quoted: bool
    nested: bool

    @classmethod
    def opened_by(cls, line: str) -> "_Fence | None":
        """Backticks after the opening ones make it inline code, not a block."""
        match = _FENCE.match(line)
        if match is None or (match["marks"][0] == "`" and "`" in match["info"]):
            return None
        container, indent = match["container"], match["indent"]
        return cls(
            marks=match["marks"],
            info=match["info"],
            # Only the first line of a list item holds its bullet or its number.
            margin=re.sub(r"[^\s>]", " ", container) + indent,
            quoted=">" in container,
            nested=bool(container) or len(indent.expandtabs(4)) >= 4,
        )

    def is_closed_by(self, line: str) -> bool:
        """The same character, at least as many times, and nothing else."""
        match = _FENCE.match(line)
        return (
            match is not None
            and match["marks"].startswith(self.marks)
            and not match["info"].strip()
            and not match["container"].strip(_QUOTE)
            and (">" in match["container"]) == self.quoted
        )

    def is_left_by(self, line: str) -> bool:
        """The end of a quote or of a list item also ends the block it holds."""
        if self.quoted:
            return not line.lstrip().startswith(">")
        return self.nested and HEADING.match(line) is not None

    def code_of(self, line: str) -> str:
        """The line without its margin, nor the spaces of a blank one."""
        code = line.removeprefix(self.margin)
        return code if code.strip(_QUOTE) else ""


def number_code_blocks(lines: Iterable[str]) -> Iterator[tuple[str, int | None]]:
    """Give each line with the number of the code block that holds it, if any."""
    fence: _Fence | None = None
    number = 0
    for line in lines:
        if fence and fence.is_left_by(line):
            fence = None
        if fence is None:
            fence = _Fence.opened_by(line)
            number += fence is not None
            yield line, number if fence else None
        else:
            yield line, number
            if fence.is_closed_by(line):
                fence = None


class BlockKind(Enum):
    """What a block is, which says where it may be cut."""

    TEXT = "text"
    CODE = "code"
    TABLE = "table"


@dataclass(frozen=True)
class Block:
    """A paragraph, a table or a code block with its fences."""

    kind: BlockKind
    lines: list[str]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    def cut(self, limit: int, count_tokens: Callable[[str], int]) -> Iterator[str]:
        """Cut a long block into smaller blocks that can each be read alone.

        They come one by one: each repeats a header or a fence, which can be long, so
        the caller stops when there are too many.

        A table is cut between two rows and repeats its header. Code is cut between
        two functions, else at a blank line, else between two lines, and each part has
        its own fences. A paragraph, and a line longer than the limit, stay as they
        are: the caller cuts them as text.
        """
        match self.kind:
            case BlockKind.TABLE:
                header, rows = self.lines[:2], self.lines[2:]
                yield from _cut_lines(
                    rows, header, header, [], [_any], limit, count_tokens
                )
            case BlockKind.CODE:
                yield from self._cut_code(limit, count_tokens)
            case _:
                yield self.text

    def _cut_code(
        self, limit: int, count_tokens: Callable[[str], int]
    ) -> Iterator[str]:
        opening, *body = self.lines
        fence = _Fence.opened_by(opening)
        if fence is None:
            yield self.text
            return
        if body and fence.is_closed_by(body[-1]):
            body.pop()

        def follows_blank_line(before: str, line: str) -> bool:
            return bool(fence.code_of(line)) and not fence.code_of(before)

        def starts_function(before: str, line: str) -> bool:
            return (
                follows_blank_line(before, line)
                and not fence.code_of(line)[0].isspace()
            )

        yield from _cut_lines(
            body,
            [opening],
            [f"{fence.margin}{fence.marks}{fence.info}"],
            [f"{fence.margin}{fence.marks}"],
            [starts_function, follows_blank_line, _any],
            limit,
            count_tokens,
        )


def read_blocks(text: str) -> Iterator[Block]:
    """Read the paragraphs, tables and code blocks of a text, in order."""
    numbered = number_code_blocks(text.split("\n"))
    for number, group in groupby(numbered, key=itemgetter(1)):
        lines = [line for line, _ in group]
        if number is None:
            yield from _read_tables_and_paragraphs(lines)
        else:
            yield Block(BlockKind.CODE, lines)


def _read_tables_and_paragraphs(lines: list[str]) -> Iterator[Block]:
    """Blank lines separate the blocks; a table can also follow a line of text."""
    kind, current = BlockKind.TEXT, []
    for index, line in enumerate(lines):
        blank = not line.strip(_QUOTE)
        starts_table = (
            kind is BlockKind.TEXT
            and "|" in line
            and index + 1 < len(lines)
            and _is_delimiter_row(lines[index + 1])
        )
        if current and (blank or starts_table):
            yield Block(kind, current)
            kind, current = BlockKind.TEXT, []
        if starts_table:
            kind = BlockKind.TABLE
        if not blank:
            current.append(line)
    if current:
        yield Block(kind, current)


def _is_delimiter_row(line: str) -> bool:
    """The row of dashes that makes a table of the line above."""
    return "|" in line and all(
        _DELIMITER_CELL.fullmatch(cell.strip())
        for cell in line.strip(_QUOTE).strip("|").split("|")
    )


# Whether a part may start with the second line, which follows the first one.
_Boundary = Callable[[str, str], bool]


def _any(_before: str, _line: str) -> bool:
    return True


def _cut_lines(
    body: list[str],
    first_head: list[str],
    next_head: list[str],
    tail: list[str],
    boundaries: list[_Boundary],
    limit: int,
    count_tokens: Callable[[str], int],
) -> Iterator[str]:
    """Cut the body and put each part between a head and a tail."""
    # Each line is counted once, with its line break: counting every candidate part
    # would take minutes for a file of short lines.
    frame = sum(count_tokens(line) + 1 for line in [*next_head, *tail])
    is_cut = False
    if frame < limit:
        _require_short_frame([*next_head, *tail])
        sized = ((line, count_tokens(line) + 1) for line in body)
        for part in _fill(sized, limit - frame, boundaries):
            if lines := _without_blank_edges([line for line, _ in part]):
                head = next_head if is_cut else first_head
                is_cut = True
                yield "\n".join([*head, *lines, *tail])
    if not is_cut:
        yield "\n".join([*first_head, *body, *tail])


def _require_short_frame(lines: list[str]) -> None:
    length = sum(map(len, lines))
    if length > MAX_REPEATED_LENGTH:
        raise DocumentLimitError(
            f"Table header or code fence exceeds {MAX_REPEATED_LENGTH} characters",
            details={
                "limit_characters": MAX_REPEATED_LENGTH,
                "repeated_characters": length,
            },
        )


_SizedLine = tuple[str, int]


def _fill(
    lines: Iterable[_SizedLine], limit: int, boundaries: list[_Boundary]
) -> Iterator[list[_SizedLine]]:
    """Put as many whole units as possible in each part.

    A unit that is too long for one part is cut at the next kind of boundary.
    """
    starts_unit, *finer = boundaries
    part: list[_SizedLine] = []
    part_size = 0
    for unit in _units(lines, starts_unit):
        size = sum(tokens for _, tokens in unit)
        if part_size + size <= limit:
            part.extend(unit)
            part_size += size
            continue
        if part:
            yield part
        part = unit
        if size > limit and finer:
            *full, part = _fill(unit, limit, finer)
            yield from full
        part_size = sum(tokens for _, tokens in part)
    if part:
        yield part


def _units(
    lines: Iterable[_SizedLine], starts_unit: _Boundary
) -> Iterator[list[_SizedLine]]:
    unit: list[_SizedLine] = []
    for line in lines:
        if unit and starts_unit(unit[-1][0], line[0]):
            yield unit
            unit = []
        unit.append(line)
    if unit:
        yield unit


def _without_blank_edges(lines: list[str]) -> list[str]:
    filled = [index for index, line in enumerate(lines) if line.strip(_QUOTE)]
    return lines[filled[0] : filled[-1] + 1] if filled else []
