"""Markdown sections retain their body and inherit ancestor heading context."""

import threading
import tracemalloc

import pytest

from app.adapters.parsing.blocks import MAX_REPEATED_LENGTH
from app.adapters.parsing.chunker import (
    MAX_HEADINGS_LENGTH,
    HierarchicalChunker,
    get_chunker,
)
from app.services.rag.models import ChunkMetadata
from app.utils.error import DocumentLimitError


async def should_split_markdown_gr20_into_two_complete_sections():
    period = """### Meilleure Période

- De juin à septembre pour des conditions favorables.
- Juillet et août sont les mois les plus fréquentés.
- Juin et septembre offrent davantage de tranquillité."""
    equipment = """### Équipement Essentiel

- Chaussures de randonnée robustes.
- Sac à dos adapté à une itinérance de plusieurs jours.
- Vêtements imperméables et chauds.
- Carte, boussole et GPS.
- Réserve d'eau et nourriture."""
    markdown = f"# GR20\n\n## Conseils Pratiques\n\n{period}\n\n{equipment}"

    chunks = await get_chunker().split(markdown)

    chunks = [chunk for chunk in chunks if chunk.is_leaf]
    assert len(chunks) == 2
    assert [chunk.content for chunk in chunks] == [period, equipment]
    assert [chunk.metadata for chunk in chunks] == [
        ChunkMetadata(
            header_path="/GR20/Conseils Pratiques/",
            section_title="Meilleure Période",
            header_level=3,
        ),
        ChunkMetadata(
            header_path="/GR20/Conseils Pratiques/",
            section_title="Équipement Essentiel",
            header_level=3,
        ),
    ]
    for chunk in chunks:
        assert chunk.embedding_text.startswith("/GR20/Conseils Pratiques/")
        assert chunk.embedding_text.endswith(chunk.content)
        assert chunk.embedding_text.count(chunk.content) == 1


async def should_split_markdown_without_leaking_ancestor_context_between_branches():
    equipment = "### Équipement\n\nEmporter des chaussures de randonnée."
    route = "### Étapes\n\nCommencer à Calenzana."
    alternative = "### Étapes\n\nTraverser les Pyrénées."
    markdown = (
        f"# GR20\n\n## Conseils\n\n{equipment}\n\n"
        f"## Itinéraire\n\n{route}\n\n# GR10\n\n{alternative}"
    )

    chunks = await get_chunker().split(markdown)

    chunks = [chunk for chunk in chunks if chunk.is_leaf]
    assert [chunk.content for chunk in chunks] == [equipment, route, alternative]
    assert [chunk.metadata.header_path for chunk in chunks] == [
        "/GR20/Conseils/",
        "/GR20/Itinéraire/",
        "/GR10/",
    ]
    assert chunks[-1].embedding_text.startswith("/GR10/")
    assert "GR20" not in chunks[-1].embedding_text
    assert "Conseils" not in chunks[1].embedding_text


async def should_split_markdown_with_a_heading_level_jump():
    section = "### Ravitaillement\n\nPrévoir de l'eau pour chaque étape."

    chunks = await get_chunker().split(f"# GR20\n\n{section}")

    chunks = [chunk for chunk in chunks if chunk.is_leaf]
    assert len(chunks) == 1
    assert chunks[0].content == section
    assert chunks[0].metadata == ChunkMetadata(
        header_path="/GR20/", section_title="Ravitaillement", header_level=3
    )
    assert chunks[0].embedding_text.startswith("/GR20/")


async def should_split_markdown_preserving_parent_intro_before_child_sections():
    introduction = "# GR20\n\nLe GR20 traverse la Corse du nord au sud."
    advice = "## Conseils\n\nUne préparation physique est recommandée."

    chunks = await get_chunker().split(f"{introduction}\n\n{advice}")

    chunks = [chunk for chunk in chunks if chunk.is_leaf]
    assert [chunk.content for chunk in chunks] == [introduction, advice]
    assert chunks[0].metadata == ChunkMetadata(
        header_path="/", section_title="GR20", header_level=1
    )
    assert chunks[1].metadata == ChunkMetadata(
        header_path="/GR20/", section_title="Conseils", header_level=2
    )


async def should_split_markdown_preserving_tables_and_headings_inside_fenced_code():
    commands = """## Commandes

Voici les commandes utiles :

| Commande | Effet |
| --- | --- |
| `pwd` | Affiche le répertoire |

```sh
# Ceci est un commentaire, pas un titre
printf '%s\\n' '# Toujours du code'
```

Le paragraphe après le code appartient à cette section."""
    summary = "## Résumé\n\nConserver toute la structure Markdown."
    markdown = f"# Guide\n\n{commands}\n\n{summary}"

    chunks = await get_chunker().split(markdown)

    chunks = [chunk for chunk in chunks if chunk.is_leaf]
    assert [chunk.content for chunk in chunks] == [commands, summary]
    assert [chunk.metadata.section_title for chunk in chunks] == [
        "Commandes",
        "Résumé",
    ]
    assert [chunk.metadata.header_path for chunk in chunks] == [
        "/Guide/",
        "/Guide/",
    ]
    assert chunks[0].embedding_text.endswith(commands)


@pytest.mark.parametrize(
    "markdown",
    [
        "",
        " \n\t\n",
        "# GR20",
        "# GR20\n\n## Conseils Pratiques\n\n### Meilleure Période\n",
    ],
)
async def should_split_markdown_without_emitting_empty_or_heading_only_chunks(markdown):
    chunks = await get_chunker().split(markdown)

    assert chunks == []


async def should_report_heading_token_limit_with_the_budget():
    chunker = HierarchicalChunker(chunk_size=16, chunk_overlap=0)
    with pytest.raises(DocumentLimitError) as caught:
        await chunker.split("# " + "heading " * 40 + "\n\nBody text.")
    assert caught.value.status_code == 413
    assert caught.value.details["limit_tokens"] == 16
    assert caught.value.details["heading_tokens"] >= 16


async def should_report_token_limit_when_the_budget_cannot_hold_one_token():
    chunker = HierarchicalChunker(chunk_size=6, chunk_overlap=0)

    with pytest.raises(DocumentLimitError) as caught:
        await chunker.split("# Titre\n\n" + "日本語 " * 20)
    assert caught.value.status_code == 413
    assert caught.value.message == (
        "Section body cannot be split within the remaining token budget"
    )
    assert caught.value.details == {
        "limit_tokens": 6,
        "heading_tokens": 4,
        "body_budget_tokens": 1,
    }


@pytest.mark.parametrize(
    "block",
    [
        "~~~sh\n# install the packages\nmake\n~~~",
        "```npm install```",
        "````md\n```\n# not a title\n```\n````",
        "1. Run:\n\n    ```sh\n    # comment\n    ```",
        "> ```sh\n> # comment\n> ```",
        # The end of the quote or of the list ends a block that is never closed.
        "> ```sh\n> make",
        "- ```sh\n  make",
    ],
)
async def should_only_take_headings_outside_code_blocks(block):
    markdown = f"# Guide\n\n{block}\n\n## Usage\n\nCall it."

    chunks = await get_chunker().split(markdown)

    leaves = [chunk for chunk in chunks if chunk.is_leaf]
    assert [leaf.content for leaf in leaves] == [
        f"# Guide\n\n{block}",
        "## Usage\n\nCall it.",
    ]
    assert leaves[1].metadata.header_path == "/Guide/"


async def should_treat_an_empty_heading_as_a_heading():
    chunks = await get_chunker().split(
        "# Guide\n\n## Install\nRun setup.\n\n## \n\n## Usage\nCall the tool."
    )

    root, *leaves = chunks
    assert [leaf.metadata.section_title for leaf in leaves] == ["Install", "Usage"]
    assert root.hierarchy.child_ids == [leaf.id for leaf in leaves]
    assert root.content.endswith("Call the tool.")
    assert await get_chunker().split("## \n") == []


async def should_keep_the_text_below_an_empty_heading():
    [guide, untitled, note] = await get_chunker().split(
        "# Guide\n\n##\n\n### Note\n\nText."
    )

    assert note.metadata.header_path == "/Guide/"
    assert note.hierarchy.parent_id == untitled.id
    assert untitled.hierarchy.parent_id == guide.id


async def should_not_take_a_line_of_hashes_for_a_heading():
    text = "Intro.\n\n##########\n\nStill the same text."

    [chunk] = await get_chunker().split(text)

    assert chunk.content == text


@pytest.mark.parametrize(
    "body",
    [
        "\n".join(f"{i},February" for i in range(1, 200)),
        ",".join(["homme", "femme", "homme"] * 80),
        # A single line of code longer than a chunk is cut as text.
        "```json\n" + ",".join(["homme", "femme", "homme"] * 80) + "\n```",
    ],
)
async def should_split_comma_separated_values_within_the_token_limit(body):
    _, *leaves = await HierarchicalChunker(chunk_size=300, chunk_overlap=0).split(
        f"# Data\n\n{body}"
    )

    assert len(leaves) > 1
    assert all(leaf.is_leaf and leaf.hierarchy.level == 1 for leaf in leaves)
    assert all(leaf.hierarchy.token_count <= 300 for leaf in leaves)
    kept = "".join(leaf.content.removeprefix("# Data\n\n") for leaf in leaves)
    assert "".join(kept.split()) == "".join(body.split())


def _function(name: str) -> str:
    steps = "\n".join(f"    total = total + {step}" for step in range(12))
    return f"def {name}(total):\n{steps}\n\n    return total"


async def _split_section(body: str) -> list[str]:
    """Give the text of each part of a long section, without its heading."""
    chunks = await HierarchicalChunker(chunk_size=200, chunk_overlap=30).split(
        f"## Usage\n\n{body}"
    )
    leaves = [chunk for chunk in chunks if chunk.is_leaf]
    assert len(leaves) > 1
    assert all(leaf.hierarchy.token_count <= 200 for leaf in leaves)
    assert all(leaf.content.startswith("## Usage\n\n") for leaf in leaves)
    return [leaf.content.removeprefix("## Usage\n\n") for leaf in leaves]


async def should_keep_a_block_whole_when_it_fits_in_a_chunk():
    code = f"```python\n{_function('first')}\n```"
    table = "| Name | Use |\n| --- | --- |\n" + "\n".join(
        f"| tool {row} | does the task {row} |" for row in range(10)
    )

    parts = await _split_section(f"{'Some words. ' * 40}\n\n{code}\n\n{table}")

    assert sum(code in part for part in parts) == 1
    assert sum(table in part for part in parts) == 1


async def should_cut_long_code_between_functions_and_close_each_part():
    names = ["first", "second", "third"]
    code = "\n\n\n".join(_function(name) for name in names)

    parts = await _split_section(f"```python\n{code}\n```")

    assert parts == [f"```python\n{_function(name)}\n```" for name in names]


async def should_cut_a_long_function_at_a_blank_line_or_between_two_lines():
    lines = [f"    value_{line} = compute({line})" for line in range(60)]
    lines[10:10] = [""]
    code = "\n".join(["def run():", *lines])

    parts = await _split_section(f"~~~py\n{code}\n~~~")

    assert all(part.startswith("~~~py\n") and part.endswith("\n~~~") for part in parts)
    assert parts[0].endswith("compute(9)\n~~~")
    kept = [line for part in parts for line in part.split("\n")[1:-1]]
    assert kept == [line for line in code.split("\n") if line]


async def should_cut_a_long_table_between_rows_and_repeat_its_header():
    header = "| Name | Use |\n| :--- | ---: |"
    rows = [f"| tool {row} | does the long task number {row} |" for row in range(40)]

    parts = await _split_section("\n".join([header, *rows]))

    assert all(part.startswith(f"{header}\n| tool ") for part in parts)
    assert [row for part in parts for row in part.split("\n")[2:]] == rows


async def should_cut_blocks_inside_quotes_and_lists_without_leaving_them():
    rows = [f"> | tool {row} | does the long task {row} |" for row in range(30)]
    quoted = "\n".join(["> | Name | Use |", "> | --- | --- |", *rows])
    lines = [f"  echo {line}" for line in range(80)]
    listed = "\n".join(["- ```sh", *lines, "  ```"])

    parts = await _split_section(f"{quoted}\n\n{listed}")

    tables = [part for part in parts if "tool" in part]
    assert len(tables) > 1
    assert all(part.startswith("> | Name | Use |\n> | ---") for part in tables)
    first, *others = [part for part in parts if "echo" in part]
    assert "- ```sh\n  echo 0\n" in first
    assert others
    assert all(part.startswith("  ```sh\n  echo ") for part in others)
    assert all(part.endswith("\n  ```") for part in [first, *others])


async def should_repeat_the_short_text_that_introduces_a_block():
    introduction = "Run the function below:"
    code = f"```python\n{_function('first')}\n```"

    parts = await _split_section(f"{'Some words. ' * 50}\n\n{introduction}\n\n{code}")

    assert parts[-1] == f"{introduction}\n\n{code}"


async def should_cut_a_table_row_longer_than_a_chunk_as_text():
    row = f"| tool | {'word ' * 300}|"

    parts = await _split_section(f"| Name | Use |\n| --- | --- |\n| a | b |\n{row}")

    assert parts[0] == "| Name | Use |\n| --- | --- |\n| a | b |"
    assert sum(part.count("word") for part in parts) >= 300


@pytest.mark.parametrize(
    "text", ["# A\n\nOne.\n\n# B\n\nTwo.\n\n# C\n\nThree.", "word " * 2000]
)
async def should_refuse_more_chunks_than_the_limit(text):
    chunker = get_chunker()

    with pytest.raises(DocumentLimitError, match="maximum chunk count") as caught:
        await chunker.split(text, max_chunks=2)

    assert caught.value.details == {"limit_chunks": 2}


async def should_refuse_titles_too_long_to_repeat_in_each_chunk():
    longest = "t" * (MAX_HEADINGS_LENGTH - len("## Usage"))
    accepted, refused = (
        f"# {title}\n\n## Usage\n\nCall it." for title in (longest, longest + "t")
    )
    chunker = HierarchicalChunker(chunk_size=300, chunk_overlap=50)

    [_, leaf] = await chunker.split(accepted)
    with pytest.raises(DocumentLimitError, match="exceed 2000 characters") as caught:
        await chunker.split(refused)

    assert leaf.metadata.header_path == f"/{longest}/"
    assert caught.value.status_code == 413
    assert caught.value.details == {
        "limit_characters": MAX_HEADINGS_LENGTH,
        "heading_characters": MAX_HEADINGS_LENGTH + 1,
    }


# One token can stand for more than a hundred spaces.
_PADDING = " " * (MAX_REPEATED_LENGTH + 1)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        pytest.param(f"#{_PADDING}A\n{'a ' * 1000}", "heading", id="before a title"),
        pytest.param(f"# A{_PADDING}\n{'a ' * 1000}", "heading", id="after a title"),
        pytest.param(
            f"| A{_PADDING}|\n|-|\n{'| b |' * 5}\n" + "| b |\n" * 500,
            "Table header",
            id="table header",
        ),
        pytest.param(
            f"```py{_PADDING}\n" + "a = 1\n" * 500 + "```", "code fence", id="fence"
        ),
    ],
)
async def should_count_the_spaces_that_each_part_repeats(text, message):
    chunker = HierarchicalChunker(chunk_size=300, chunk_overlap=50)

    with pytest.raises(DocumentLimitError, match=message) as caught:
        await chunker.split(text)

    assert caught.value.status_code == 413


@pytest.mark.parametrize(
    ("text", "chunk_size"),
    [
        ("# Data\n\n" + "homme," * 10_100, 300),
        ("# \no,homme,homme,homme,m\n~~~h\ne\n  #n", 12),
        # Cut letter by letter, which a table then joins again, and where only blanks
        # are left, not at all.
        ("# Word\n\n" + "a" * 5_000, 300),
        ("| A |\n|---|\n| " + "a" * 5_000 + " |", 300),
        ("# Blank\n\na" + "\t\n" * 5_000 + "a", 300),
    ],
)
async def should_accept_as_many_chunks_as_the_limit(text, chunk_size):
    """These pieces hold more tokens once joined: they are cut again, smaller.

    The first cut must not be what counts, because it can give more parts.
    """
    chunker = HierarchicalChunker(chunk_size=chunk_size, chunk_overlap=0)
    count = len(await chunker.split(text))

    chunks = await chunker.split(text, max_chunks=count)

    assert len(chunks) == count
    with pytest.raises(DocumentLimitError, match="maximum chunk count"):
        await chunker.split(text, max_chunks=count - 1)


async def should_refuse_a_long_code_block_before_reading_its_lines():
    chunker = HierarchicalChunker(chunk_size=300, chunk_overlap=50)
    count_tokens, calls = chunker.tokenizer, []

    def record_call(text):
        calls.append(len(text))
        return count_tokens(text)

    chunker.tokenizer = record_call
    # Without a blank line, all of it is one unit.
    with pytest.raises(DocumentLimitError, match="maximum chunk count"):
        await chunker.split("```\n" + "a\n" * 20_000 + "```", max_chunks=5)

    assert len(calls) < 10


# Few tokens, many characters: a header that each part can repeat.
_LONG = "-" * (MAX_REPEATED_LENGTH - 1000)
_WORDS = "a " * 175


@pytest.mark.parametrize(
    ("text", "max_chunks"),
    [
        pytest.param("# Title\n" + "## A\nb\n" * 100_000, 5, id="sections"),
        pytest.param("#\n" * 200_000 + "Text.", 5, id="empty headings"),
        pytest.param(f"# {'a ' * 246}\n" + "a " * 100_000, 5, id="overlap"),
        # What is repeated leaves room for four lines in each part. The limit is high
        # enough for the whole block, whose parts are then counted one by one.
        pytest.param(
            f"| {_WORDS}|\n|{_LONG}|\n" + "|\n" * 20_000, 100, id="table header"
        ),
        pytest.param(
            f"```{_LONG} {_WORDS}\n" + "a\n" * 20_000 + "```", 100, id="code fence"
        ),
    ],
)
async def should_not_grow_in_memory_beyond_the_chunk_limit(text, max_chunks):
    """The limit must stop the work itself, not only refuse its result."""
    chunker = HierarchicalChunker(chunk_size=300, chunk_overlap=50)
    tracemalloc.start()
    try:
        with pytest.raises(DocumentLimitError, match="maximum chunk count"):
            await chunker.split(f"{text}\n\n{'word ' * 60_000}", max_chunks)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 20 * 1024 * 1024


async def should_leave_the_event_loop_free_while_splitting():
    chunker = HierarchicalChunker(chunk_size=300, chunk_overlap=50)
    count_tokens, threads = chunker.tokenizer, set()

    def record_thread(text):
        threads.add(threading.current_thread())
        return count_tokens(text)

    chunker.tokenizer = record_thread

    await chunker.split("# Guide\n\nText.")

    assert threads
    assert threading.current_thread() not in threads


async def should_split_markdown_nesting_headings_deeper_than_six_levels():
    deep = "####### Détail\n\nCorps du détail."

    chunks = await get_chunker().split(f"# GR20\n\n{deep}")

    root, leaf = chunks
    assert leaf.content == deep
    assert leaf.metadata.header_level == 7
    assert leaf.hierarchy.parent_id == root.id
