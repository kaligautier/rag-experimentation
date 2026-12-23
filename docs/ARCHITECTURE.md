# Architecture

## Overview

This template follows hexagonal architecture with clear layer separation and ADK framework conventions.

## Layer Structure

```
┌─────────────────────────────────────┐
│  Presentation (main.py, routes/)    │  HTTP interface
└─────────────────────────────────────┘
             ↓
┌─────────────────────────────────────┐
│  Application (services/)             │  Business logic
└─────────────────────────────────────┘
             ↓
┌─────────────────────────────────────┐
│  Domain (components/agents/)         │  Agent definitions
└─────────────────────────────────────┘
             ↓
┌─────────────────────────────────────┐
│  Infrastructure (config/, utils/)    │  Configuration, logging
└─────────────────────────────────────┘
```

## Key Decisions

### 1. Component-Based Organization

```
components/
├── agents/      # ADK auto-detects subfolders
├── tools/       # Custom Python + MCP servers
└── callbacks/   # Lifecycle hooks
```

**Why:** Clear separation, ADK conventions, scalability.

### 2. Services Layer Separation

Business logic lives in `services/`, ADK adapters in `tools/`.

**Benefits:**
- Framework-independent business logic
- Testable without ADK overhead
- Reusable across contexts

### 3. Pydantic Settings

Environment-driven configuration with type safety and validation.

**Why:** Type safety, automatic .env loading, clear defaults.

### 4. Jinja2 Instructions

Templates with frontmatter metadata for agent instructions.

**Why:** Separates content from code, supports variables, version control friendly.

### 5. Error Hierarchy

Custom exceptions with automatic HTTP status mapping.

```python
class AppError(Exception):
    error_code: ErrorCode
    status_code: int  # Auto-mapped
    message: str
    details: dict
```

### 6. Ports, Adapters and One Composition Root

The RAG services are written against `ports/rag`. Only `dependencies.py` knows which
adapter stands behind each port.

```
routes/rag.py ──┐                       ┌── services/rag ──> ports/rag
                ├──> dependencies.py ───┤                        ▲
tools/custom ───┘                       └── adapters ────────────┘
```

- **A service receives everything in its constructor**: the unit of work, the model, the
  storage, the chunker, the settings. A test passes doubles, without patching a module.
- **The service owns the transaction.** `RagUnitOfWork` holds the repository and the
  commit; routes and tools call one method and never commit.
- **Another storage or model** is a new adapter and one line in `dependencies.py`.
- **The rule is checked**: `just lint` refuses an import of an adapter, SQLAlchemy,
  FastAPI or ADK in `services/` and `ports/` (`banned-api` in `pyproject.toml`).

**Why:** Indexing and search can be read, tested and reused without the database, the
model or the web framework.

## File Organization

### Root Agent Pattern

```
components/agents/root/
├── __init__.py
└── agent.py  # Must export 'root_agent' variable
```

**Critical:** Variable name must match folder name for ADK auto-detection.

### Tools Structure

```
components/tools/
├── custom/      # Python functions
│   └── example_tool.py
└── mcp/         # MCP server integrations
```

### Services Structure

```
services/
├── calculator_service.py  # Pure Python
└── time_service.py        # No ADK dependencies
```

## Configuration Flow

1. Environment variables (highest priority)
2. `.env` file (auto-loaded if not Docker)
3. Default values in `settings.py`

## Error Handling

```python
# Service raises standard exceptions
raise ValueError("Division by zero")

# Tool wraps as ToolExecutionError
raise ToolExecutionError(
    message=str(e),
    details={"operation": "divide", "a": 10, "b": 0}
)
```

## Testing Strategy

- **Services:** Fast unit tests, no ADK
- **Tools:** Integration tests with mocked ToolContext
- **Agent:** End-to-end tests via API

## Design Principles

1. **Dependency Direction:** Outer → Inner layers only
2. **Framework Independence:** Business logic has no ADK imports
3. **Type Safety:** Enums for operations, Pydantic for config
4. **Clear Boundaries:** Each layer has single responsibility
