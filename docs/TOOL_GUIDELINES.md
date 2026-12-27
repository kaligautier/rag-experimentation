# Tool Guidelines

## Decision: MCP vs Custom Tools

This project only has custom Python tools, in `components/tools/custom/`.

### Use MCP Servers When

✅ **External data sources**
- PostgreSQL, MongoDB, Redis
- REST APIs, external services

✅ **Reusable across projects**
- Shared toolsets
- Centrally managed definitions

✅ **Third-party integrations**
- GitLab, GitHub, Confluence, Jira
- Pre-built MCP servers available

✅ **Declarative queries**
- SQL-based operations
- Complex data transformations

### Use Custom Python Tools When

✅ **Custom business logic**
- Domain-specific operations
- Python-specific processing

✅ **Simple operations**
- Quick implementations
- Minimal external dependencies

✅ **Python libraries needed**
- NumPy, Pandas processing
- ML model inference
- File processing

> [!Note]
> Check for existing [ADK's built-in tools](https://google.github.io/adk-docs/tools/built-in-tools/#built-in-tools) before creating custom ones.

## Custom Tools Implementation

```python
# components/tools/custom/my_tool.py
import logging

from google.adk.tools import ToolContext

from app.components.tools.custom._errors import tool_error_result
from app.services.my_service import process_data
from app.utils.tool_message import ToolAction

logger = logging.getLogger(__name__)


def my_tool(data: str, tool_context: ToolContext | None = None) -> dict:
    """What the tool does and when to call it.

    Args:
        data: What to give it
    """
    try:
        return process_data(data)
    except Exception as error:
        return tool_error_result(error, ToolAction.MY_TOOL, logger)
```

- The model reads the signature and the docstring: write them for it.
- ADK gives `tool_context` itself and does not show it to the model.
- Return errors, do not raise them. `tool_error_result` shows the message of an `AppError`
  only; any other exception becomes a generic message.
- Write every text that the model reads from a tool in `utils/tool_message.py`, as
  `utils/error.py` does for the errors: `ToolAction` names the tool in a failure,
  `ToolMessage` holds the templates, filled with `.format(...)`.
- A tool is `async def` when it awaits something. `FunctionTool` is optional: ADK wraps a
  plain function.

Then add it to `tools` of `assistant_agent`, in `components/agents/root/agent.py`, and name
it in `instructions/templates/agent_instruction.j2`.

## Testing

`mock_tool_context` comes from `src/test/unit/conftest.py`. Test functions are named
`should_*`: pytest does not collect `test_*` functions here.

```python
# src/test/unit/components/tools/test_my_tool.py
def should_return_the_processed_data(mock_tool_context):
    assert my_tool("input", mock_tool_context) == {"processed": "INPUT"}
```
