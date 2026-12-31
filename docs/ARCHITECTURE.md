# Architecture

## Overview

The RAG follows a hexagonal architecture: its services depend on ports, and adapters
provide the database, the models and the storage. Google ADK runs the agent.

## Layer Structure

```
main.py, application.py          FastAPI app and error handlers
middleware/                      check of the Host header, before every route
routes/, components/             HTTP routes; ADK agent, tools and hooks
        │
        ▼
dependencies.py                  gives the services their adapters
        │
        ▼
services/ ──> ports/ <── adapters/     logic; what it needs; what provides it

config/, utils/                  settings, errors, logging, spans: used by every layer
```

## Key Decisions

### 1. Component-Based Organization

```
components/
├── agents/      # ADK auto-detects subfolders
├── tools/       # Python tools of the agent
├── callbacks/   # Lifecycle hooks of the agent
├── classifiers/ # Typed questions to a decision model
└── plugins/     # Hooks of every run: the choice of the domain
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

**Why:** A wrong setting stops the start-up and is named, without showing its value.

### 4. Jinja2 Instructions

Templates with frontmatter metadata for agent instructions.

**Why:** Separates content from code, supports variables, version control friendly.

### 5. Error Hierarchy

Each error is a class that holds its code, its HTTP status and its message, in
`utils/error.py`:

```python
class DomainNotFoundError(AppError):
    error_code = ErrorCode.DOMAIN_NOT_FOUND
    status_code = 404
    default_message = "This domain does not exist"

raise DomainNotFoundError(details={"domain": name})
```

### 6. Ports, Adapters and One Composition Root

The RAG services are written against `ports/rag`. Only `dependencies.py` gives them the
adapter that stands behind each port.

```
routes/ ────────┐                       ┌── services/rag ──> ports/rag
                ├──> dependencies.py ───┤                        ▲
tools/custom ───┘                       └── adapters ────────────┘
```

- **A service receives everything in its constructor**: the unit of work, the model, the
  storage, the chunker, the settings. A test passes doubles, without patching a module.
- **The service owns the transaction.** `RagUnitOfWork` holds the repository and the
  commit; routes and tools call one method and never commit.
- **Admin routes share one router.** `routes/admin.py` asks for the admin token once, on
  the router: a route added there is protected without a line of its own.
- **Another storage or embedding model** is a new adapter, returned by the factory that
  `dependencies.py` calls: `get_storage()` or `get_embeddings_client()`.
- **Three other files import adapters**: `application.py` checks the schema at start-up and
  closes the database and the embedding client at shutdown; `agent.py` creates the agent's
  model, and `domain_classifier.py` the one that chooses a domain.
- **The rule is checked**: `just lint` refuses an import of an adapter, SQLAlchemy,
  FastAPI or ADK in `services/` and `ports/` (`banned-api` in `pyproject.toml`).

**Why:** Indexing and search can be read, tested and reused without the database, the
model or the web framework.

## Root Agent

ADK loads `components/agents/<name>/agent.py` and reads the variable `root_agent`: that name
never changes, whatever the folder is called. Here it is a `Workflow` with one node, the
`LlmAgent` called `assistant_agent`.

## Configuration Flow

1. Environment variables (highest priority)
2. `.env` file, unless `DOCKER_ENV` is set
3. Default values in `settings.py`

## Error Handling

Services and adapters raise a typed `AppError` subclass for anything a client can see. The
calculator is the exception: it raises a plain `ValueError` for a division by zero or a
result that is too large, which its tool converts to `InvalidInputError`. Then:

- a route lets it through, and the handlers of `application.py` render its status with
  `{error_code, message, details}`;
- a tool returns it with `tool_error_result(...)`, so that the agent can read it.

An unexpected exception becomes a generic message; its text only goes to the logs.

## Testing Strategy

- **Services:** unit tests, with doubles of the ports in the constructor
- **Tools:** unit tests with a mocked `ToolContext`
- **Database, migrations and API:** integration tests on PostgreSQL, without a model
- **Agent answers:** the evaluation suites, see [EVAL.md](../EVAL.md)
