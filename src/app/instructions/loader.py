"""Load the instructions of an agent from a Jinja2 template with a frontmatter."""

from pathlib import Path
from typing import Any

import frontmatter
from jinja2 import Environment, StrictUndefined, select_autoescape

from app.utils.error import InstructionError

TEMPLATES_DIR = Path(__file__).parent / "templates"


def load_instructions(
    template: str, templates_dir: Path = TEMPLATES_DIR, **variables: Any
) -> str:
    """Render ``<template>.j2``, without its frontmatter.

    Raises:
        InstructionError: The template cannot be read, or needs another variable.
    """
    path = templates_dir / f"{template}.j2"
    try:
        content = frontmatter.loads(path.read_text(encoding="utf-8")).content
        environment = Environment(
            undefined=StrictUndefined,
            # A model reads this text, not a browser: "&" must not become "&amp;".
            autoescape=select_autoescape(default_for_string=False),
        )
        return environment.from_string(content).render(**variables)
    except Exception as error:  # Of the file system, the YAML parser or Jinja2.
        raise InstructionError(
            f"The instructions {path.name} cannot be loaded",
            details={"template": template, "error": str(error)},
        ) from error
