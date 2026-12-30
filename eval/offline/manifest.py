"""Offline evaluation corpus: the documents indexed in the ``rag_eval`` database."""

from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIRECTORY = Path(__file__).resolve().parent / "corpus"

# Bump with any document change; datasets record the version they were written for.
CORPUS_VERSION = "2026-12-19"

CORPUS_FILES = (
    REPOSITORY_ROOT / "docs" / "fixtures" / "gr20.md",
    CORPUS_DIRECTORY / "tmb.md",
    CORPUS_DIRECTORY / "gr10.md",
    CORPUS_DIRECTORY / "gr5.md",
    # Fictional trail: answers cannot come from the model's memory.
    CORPUS_DIRECTORY / "orvane.md",
)


def corpus_uri(path: Path) -> str:
    """URI a corpus file is indexed under; it names the corpus version."""
    return f"eval-corpus/{CORPUS_VERSION}/{path.name}"
