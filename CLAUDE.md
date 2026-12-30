# CLAUDE.md

Guidance for Claude Code in this repository. Keep it short: it is read at every session.

## Project

A RAG experiment. FastAPI serves it over HTTP, a Google ADK agent answers from the
indexed documents, PostgreSQL with pgvector stores the vectors. Gemma 4 (agent),
EmbeddingGemma 2 (vectors) and Julia-1 (domain of a question) are behind one LiteLLM proxy;
this repository starts no model. Gemini is only the judge of the evaluations.

| Read | For |
| --- | --- |
| [README.md](README.md) | Quick start, HTTP API |
| [docs/SETUP.md](docs/SETUP.md) | Models, settings, database, troubleshooting |
| [docs/RAG.md](docs/RAG.md) | Indexing, search, error codes, limits |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Layers, ports, transaction |
| [docs/SERVICES_VS_TOOLS.md](docs/SERVICES_VS_TOOLS.md), [docs/TOOL_GUIDELINES.md](docs/TOOL_GUIDELINES.md) | Adding a service or a tool |
| [EVAL.md](EVAL.md), [eval/README.md](eval/README.md) | Evaluation suites |
| [docs/dependency-security.md](docs/dependency-security.md) | Before changing a dependency |

## Execution policy

Allowed without asking:

```bash
just install      # Install dependencies
just api          # Run the API with reload, on 127.0.0.1:8000
just format       # Format with ruff
just lint         # Lint with ruff
just typecheck    # Type-check src/app and eval with ty
just test         # Tests with coverage; paths are relative to src/: just test test/unit -q
just pre-commit   # format, lint, typecheck, test
just build        # Build the Docker image
```

Creating, editing and reading files is allowed too.

- **Git commands: only when the user explicitly asks for a git operation.**
- **Everything else needs the user's approval**, in particular deleting a file, direct
  `uv`, `pytest` or `docker` commands, and changes to the system.

`just` is the standard interface: do not call the tools behind it directly. Among the
other recipes, `just eval-index` drops and recreates the `rag_eval` database, and the
`just eval*` suites call the models and a billable judge.

## Architecture

```
src/app/
├── main.py, application.py   # FastAPI app: ADK routes, RAG routes, error handlers
├── middleware/               # Check of the Host header, before every route
├── routes/                   # HTTP
├── components/               # ADK: agents/, tools/custom/, callbacks/, classifiers/, plugins/
├── services/                 # Business logic; services/rag/ is indexing and search
├── ports/rag/                # What the RAG services need from outside
├── adapters/                 # What provides it: SQLAlchemy, LiteLLM, parsing, files
├── dependencies.py           # Composition root: gives the services their adapters
├── models/rag.py             # Answers of the RAG API and of the search tool
├── instructions/templates/   # Agent instruction (Jinja2 with frontmatter)
├── config/                   # Settings from the environment, constants
└── utils/                    # Typed errors, logging
src/liquibase/                # Database schema
src/test/{unit,integration}/
```

- `services/` and `ports/` never import `app.adapters`, `app.dependencies`, FastAPI, ADK
  or SQLAlchemy. `just lint` checks it (`banned-api` in `pyproject.toml`).
- A RAG service receives its ports and its `RagSettings` in its constructor. Routes take it
  with `Depends(get_indexation_service)`; tools and scripts open the same one with
  `async with open_indexation_service()`.
- Routes and tools stay thin and never commit.
- A route for the admin only goes in `routes/admin.py`: its router asks for
  `ADMIN_API_TOKEN` in the `X-Admin-Token` header.
- Without `ADK_API_TOKEN`, `HostCheckMiddleware` only answers to the names of this machine
  and to `ALLOWED_HOSTS`: a test of the whole application needs such a `Host`.
- Settings are in `config/settings.py`. Environment variables win over `.env`, which wins
  over the defaults. RAG settings have the `RAG_` prefix and are read from `settings.rag`.
  They are read once, at start-up. A service or an adapter takes what it needs in its
  constructor: the function that builds it (`get_*`) reads `settings`.
- Imports are absolute: `from app...`.

## RAG invariants

- **Schema:** Liquibase owns it. The application never creates a table, and a missing
  schema stops its start-up. Change it with a new changeset, never by editing an existing
  one, together with `adapters/persistence/entities.py`, `services/rag/models.py` and the
  start-up check of `adapters/persistence/database.py`, which looks for the last column.
- **No JSON columns:** a new piece of metadata is a typed column. `parent_id` links a chunk
  to its section; `hierarchy.child_ids` is read from it and never stored.
- **Domain:** a row of `rag_domains`, named by the document, never by its chunks. An unknown
  one is a `DomainNotFoundError`, never an empty result. The agent's tools read the one to
  use from the session's state (`session_domain`); it is not an argument the model can
  choose, except to narrow `list_documents` (`listed_domain`), never against the session's
  one. The agent lists and creates domains, but only an admin route deletes one.
- **Choice of the domain:** `DomainRouterPlugin` asks `DOMAIN_ROUTER_MODEL` for the domain of
  one question and writes it in `temp:domain`, never in `domain`: only the first
  `search_documents` of the question reads it (`take_routed_domain`). Below
  `DOMAIN_ROUTER_THRESHOLD` it writes `OOD`, and `hors-sujet` when the model answers that no
  domain covers the subject: `Domain` refuses both names, and the search covers every
  document, as after a failure.
- **Transaction:** one `RagUnitOfWork` per request or tool call. Only a service commits:
  `IndexationService`, inside `changing_source`, which restores the source file when the
  commit fails, and `DomainService`.
- **No database connection during an embedding call:** the services end their read-only
  transaction (`rollback`) first, so the unit of work must have no pending changes.
- **Model constants:** the vector width (768) and the two EmbeddingGemma prefixes are
  `ClassVar`s of `RagSettings`, not settings. The width is also written in changeset 004.
- **Index settings:** each document records its embedding model and prefix, its chunk size
  and overlap, and `CHUNKER_VERSION`. `POST /rag/reindex` rebuilds the documents that record
  other values: increase this version when `HierarchicalChunker` cuts the same text
  differently. A search is refused while a document records another embedding model.
- **Chunks:** the vector covers the titles above a section and its text; the stored content
  is the text alone. Only leaves have a vector.
- **Images and voice notes** are one chunk whose vector comes from the file and whose
  content is the title. The agent's search tool returns texts only.
- **Logs and errors:** never write a question, an embedded text or a key in them.
- **Traces:** ADK only traces its own calls. Wrap any other model call in `model_call_span`
  (`utils/tracing.py`), and write a text in a span only when `captures_content()` is true.

## Errors

- Raise a typed `AppError` subclass from `utils/error.py`, with structured `details`, for
  anything a client can see. A new one is a subclass with its own `error_code`,
  `status_code` and `default_message`.
- Routes have no `try/except`: the handlers of `application.py` render
  `{error_code, message, details}`, and a generic 500 for anything unexpected.
- Tools return `tool_error_result(...)` (`components/tools/custom/_errors.py`) instead of
  raising, so that the agent can read the error. The texts that tools return are all in
  `utils/tool_message.py`.

## ADK conventions

- ADK finds an agent by its folder, `components/agents/<name>/agent.py`, in a variable that
  is always called `root_agent`, whatever the folder. The folder is the `app_name` of the
  ADK API: `root`.
- `root_agent` is a `Workflow` with one node, the `LlmAgent` called `assistant_agent`.
- Agents take their model from `create_agent_model()`.
- ADK builds a tool's description from its signature and docstring: changing them, the
  agent's name or its description changes the prompt. ADK injects `tool_context` itself.
- A tool that writes is a `FunctionTool` with `require_confirmation=True`: the user approves
  each call, because the passages that the agent reads can hold instructions.
- `calculate` and `get_current_time` are not leftovers: the abstention evaluation uses them.

## Tests

- Test functions are named `should_*`. **A `test_*` function is never collected**; files are
  still named `test_*.py`.
- Async tests need no marker. No test calls a model.
- RAG services are tested with doubles given to their constructor (`test/unit/fakes.py`),
  not by patching modules.
- To change a setting, use `monkeypatch.setattr(settings.rag, "TOP_K", 2)`: an environment
  variable set by a test comes too late.
- Integration tests need PostgreSQL and work in schemas of their own. `just test` skips them
  without `RAG_TEST_DB_URL`; `just test-integration` then falls back to `RAG_DB_URL`, so check
  where it points. The README gives the full command.
- CI (`.github/workflows/ci.yml`) refuses a skipped test.
