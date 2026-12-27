"""Unit tests for the instructions of the agents."""

import pytest

from app.instructions.loader import load_instructions
from app.utils.error import InstructionError


@pytest.fixture
def write_template(tmp_path):
    def write(content: str) -> None:
        (tmp_path / "greeting.j2").write_text(content, encoding="utf-8")

    return write


def should_load_the_instructions_of_the_agent_without_the_frontmatter():
    instructions = load_instructions("agent_instruction")

    assert instructions.startswith("You are an AI assistant")


def should_render_the_variables(write_template, tmp_path):
    write_template(
        "---\ndescription: Être accueilli\n---\n"
        "Été, {{ name }}!{% if polite %} Merci.{% endif %}"
    )

    assert load_instructions("greeting", tmp_path, name="Alice", polite=True) == (
        "Été, Alice! Merci."
    )


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (None, "greeting.j2"),
        ("Hello {{ name }}", "'name' is undefined"),
        ("{% invalid syntax %}", "unknown tag 'invalid'"),
        ("---\n[\n---\nHello", ""),
    ],
)
def should_say_which_template_is_missing_or_broken(
    write_template, tmp_path, content, reason
):
    if content is not None:
        write_template(content)

    with pytest.raises(InstructionError, match=r"greeting\.j2") as caught:
        load_instructions("greeting", tmp_path)

    assert caught.value.details["template"] == "greeting"
    assert reason in caught.value.details["error"]
