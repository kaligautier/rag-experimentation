"""Markdown sections retain their body and inherit ancestor heading context."""

import threading

import pytest

from app.adapters.parsing.chunker import HierarchicalChunker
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

    chunks = await HierarchicalChunker().split(markdown)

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

    chunks = await HierarchicalChunker().split(markdown)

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

    chunks = await HierarchicalChunker().split(f"# GR20\n\n{section}")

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

    chunks = await HierarchicalChunker().split(f"{introduction}\n\n{advice}")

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

    chunks = await HierarchicalChunker().split(markdown)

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
    chunks = await HierarchicalChunker().split(markdown)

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

    chunks = await HierarchicalChunker().split(markdown)

    leaves = [chunk for chunk in chunks if chunk.is_leaf]
    assert [leaf.content for leaf in leaves] == [
        f"# Guide\n\n{block}",
        "## Usage\n\nCall it.",
    ]
    assert leaves[1].metadata.header_path == "/Guide/"


async def should_treat_an_empty_heading_as_a_heading():
    chunks = await HierarchicalChunker().split(
        "# Guide\n\n## Install\nRun setup.\n\n## \n\n## Usage\nCall the tool."
    )

    root, *leaves = chunks
    assert [leaf.metadata.section_title for leaf in leaves] == ["Install", "Usage"]
    assert root.hierarchy.child_ids == [leaf.id for leaf in leaves]
    assert root.content.endswith("Call the tool.")
    assert await HierarchicalChunker().split("## \n") == []


async def should_keep_the_text_below_an_empty_heading():
    [guide, untitled, note] = await HierarchicalChunker().split(
        "# Guide\n\n##\n\n### Note\n\nText."
    )

    assert note.metadata.header_path == "/Guide/"
    assert note.hierarchy.parent_id == untitled.id
    assert untitled.hierarchy.parent_id == guide.id


async def should_not_take_a_line_of_hashes_for_a_heading():
    text = "Intro.\n\n##########\n\nStill the same text."

    [chunk] = await HierarchicalChunker().split(text)

    assert chunk.content == text


@pytest.mark.parametrize(
    "body",
    [
        "```csv\n" + "\n".join(f"{i},February" for i in range(1, 200)) + "\n```",
        ",".join(["homme", "femme", "homme"] * 80),
    ],
)
async def should_split_comma_separated_values_within_the_token_limit(body):
    root, *leaves = await HierarchicalChunker(chunk_size=300, chunk_overlap=0).split(
        f"# Data\n\n{body}"
    )

    assert len(leaves) > 1
    assert all(leaf.is_leaf and leaf.hierarchy.level == 1 for leaf in leaves)
    assert all(leaf.hierarchy.token_count <= 300 for leaf in leaves)
    kept = "".join(leaf.content.removeprefix("# Data\n\n") for leaf in leaves)
    assert "".join(kept.split()) == "".join(body.split())


@pytest.mark.parametrize(
    "text", ["# A\n\nOne.\n\n# B\n\nTwo.\n\n# C\n\nThree.", "word " * 2000]
)
async def should_refuse_more_chunks_than_the_limit(text):
    with pytest.raises(DocumentLimitError, match="maximum chunk count") as caught:
        await HierarchicalChunker().split(text, max_chunks=2)

    assert caught.value.details == {"limit_chunks": 2}


async def should_leave_the_event_loop_free_while_splitting():
    chunker = HierarchicalChunker()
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

    chunks = await HierarchicalChunker().split(f"# GR20\n\n{deep}")

    root, leaf = chunks
    assert leaf.content == deep
    assert leaf.metadata.header_level == 7
    assert leaf.hierarchy.parent_id == root.id
