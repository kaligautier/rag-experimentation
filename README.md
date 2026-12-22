# RAG experimentation

[Evaluation](EVAL.md)

Local Markdown retrieval using FastAPI, Google ADK, PostgreSQL/pgvector and
Vertex AI embeddings. HTTP endpoints and agent tools share the same RAG services.

## Setup and checks

```bash
just install
cp .env.example .env
# Configure the GOOGLE_* settings in .env.
just lint
just test test/unit
gcloud auth application-default login
docker compose up -d postgres
just migrate
just api 8000
```

These steps use Gemini on Vertex AI. For models served on your machine, follow
[Local RAG](docs/LOCAL_MODELS.md) instead.

The existing API listens on http://127.0.0.1:8000. RAG models, ports, typed errors
and settings are defined in `src/app/services/rag/models.py`, `src/app/ports/rag`,
`src/app/utils/error.py` and `src/app/config/settings.py`. Dependencies and the
lockfile are updated together. The optional local PostgreSQL container uses
127.0.0.1:15433 (`docker compose up -d postgres`).

## LiteLLM, Gemma 4 and other models

**To run everything on your machine with Gemma 4 and EmbeddingGemma 2, follow the
[step-by-step guide](docs/LOCAL_MODELS.md).** This section is the reference.

By default the agent uses Gemini and the embeddings use `gemini-embedding-001`,
both on Vertex AI. This repository does not start any model: it is a client.
Settings point it to a LiteLLM proxy, local or remote.

**Agent model.** Set `LITELLM_MODEL`; `MODEL` is ignored while it is set.

| Target | Settings |
| --- | --- |
| LiteLLM proxy, or any OpenAI-compatible server | `LITELLM_MODEL=openai/<model name>`, `LITELLM_API_BASE=http://127.0.0.1:4000/v1`, `LITELLM_API_KEY` when the server asks for one |
| Gemma 4 on Vertex AI, without a proxy | `LITELLM_MODEL=vertex_ai/google/gemma-4-26b-a4b-it-maas` (uses `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` and Google ADC) |

A `vertex_ai/` model never goes through `LITELLM_API_BASE`, even when the
embeddings do. LiteLLM knows this Gemma 4 model in `global` only: it replaces any
other `GOOGLE_CLOUD_LOCATION` with `global` and only logs a warning. The application
therefore refuses to start with another location: do not use this route when the
data must stay in a region. `RAG_EMBEDDING_LOCATION` can still keep the embeddings
in one. An `openai/` model needs
`LITELLM_API_BASE`; without it the application refuses to start, because LiteLLM
would call api.openai.com.

The proxy route was exercised with Gemma 4 12B behind a local LiteLLM proxy, tool
calls included. The Vertex route is configured as LiteLLM documents it and has
not been called from this repository.

**Embeddings.** `RAG_EMBEDDING_PROVIDER=litellm` asks the same proxy
(`LITELLM_API_BASE`, `LITELLM_API_KEY`) instead of Vertex AI. The application
refuses to start when `LITELLM_API_BASE` is missing or is not an `http(s)://`
address. Five settings describe the model, shown here for EmbeddingGemma 2:

| Setting | EmbeddingGemma 2 |
| --- | --- |
| `RAG_EMBEDDING_MODEL` | its name on the proxy, e.g. `embeddinggemma-2` |
| `RAG_EMBEDDING_DIMENSIONS` | `768` |
| `RAG_EMBEDDING_QUERY_PREFIX` | `task: search result \| query: ` |
| `RAG_EMBEDDING_DOCUMENT_PREFIX` | `title: none \| text: ` |
| `RAG_CHUNK_SIZE` | below the model's input limit, with room for the prefix and the heading path |

The prefixes are empty by default, for models trained without one; those of
EmbeddingGemma end with a space. Chunks are sent `RAG_EMBEDDING_BATCH_SIZE` per
request; set it to 1 for a model that takes one text per request. No task type is
sent: models that need one, such as `gemini-embedding-001`, belong on the Vertex
provider. A search with fewer dimensions keeps the start of the vector and
normalizes it again, which is only valid for models trained with Matryoshka
Representation Learning.

Some servers cut a text that is too long without saying so, and the end of the
chunk is then never found. Before the first document it indexes, the application
sends two texts of about `RAG_CHUNK_SIZE` tokens that differ only at the end, and
refuses to index (500) if their vectors are the same. Token counts vary between
models, so also turn truncation off where the model is served (`truncate: false` for Ollama, `--auto-truncate false` for Text
Embeddings Inference, `autoTruncate: false` for Vertex AI), so that the request
fails instead. A server that already refuses long texts passes this check, and only
a document with a chunk above its limit fails. llama.cpp refuses more than 512
tokens by default: start `llama-server` with `--batch-size 2048 --ubatch-size 2048`,
or lower `RAG_CHUNK_SIZE`.

A failure of the proxy is reported with the status a gateway owes its callers
(RFC 9110). While indexing, a 429 or a 503 is retried up to five times, after the
delay the proxy asks for. Neither the response nor the application's logs quote the
embedded texts.

| At the proxy | Status | `error_code` |
| --- | --- | --- |
| Unreachable, or answers 429 or 503 | 503 | `EMBEDDING_UNAVAILABLE` |
| No answer within 60 seconds, or answers 408 or 504 | 504 | `EMBEDDING_TIMEOUT` |
| Another 5xx, or an answer that is not one valid embedding per text | 502 | `EMBEDDING_ERROR` |
| Refuses access (401, 403: the key, or its right to use the model), refuses the request (another 4xx: address, model name, batch size, or a text too long for the model), or the model does not return exactly `RAG_EMBEDDING_DIMENSIONS` values | 500 | `CONFIGURATION_ERROR` |

Vectors from two models are not comparable, and the column width differs (768
instead of 3072). Follow the rule in Persistence: give each model its own
`RAG_DB_SCHEMA` in the database, or its own database, migrate it at the model's
width and index the source files again. When the width is the same, each document
records the provider, model and document prefix it was embedded with: uploading the
file again rebuilds its chunks when they changed, and a search answers 503 while a
document records another model. `just migrate-external` migrates any PostgreSQL from
`LIQUIBASE_COMMAND_URL`, `LIQUIBASE_COMMAND_USERNAME`, `LIQUIBASE_COMMAND_PASSWORD`,
`RAG_DB_SCHEMA` and `RAG_EMBEDDING_DIMENSIONS`. It runs in a container, where
`127.0.0.1` is the container itself. For a database on this machine, use the
host `host.docker.internal` with Docker Desktop, or `just migrate-external host` on
Linux.

**Starting on a proxy.** Keys and passwords are secrets: export them from a
secret store when starting, never write them in a file. The `GOOGLE_*` settings
remain required.

```bash
export LITELLM_API_BASE=http://127.0.0.1:4000/v1 LITELLM_MODEL=openai/active
export RAG_EMBEDDING_PROVIDER=litellm RAG_EMBEDDING_MODEL=embeddinggemma-2 RAG_EMBEDDING_DIMENSIONS=768
export RAG_EMBEDDING_QUERY_PREFIX='task: search result | query: ' RAG_EMBEDDING_DOCUMENT_PREFIX='title: none | text: '
# postgresql+asyncpg://user:password@host:port/database, migrated at 768 dimensions
export RAG_DB_URL="$(<command that prints the database URL from your secret store>)"
export LITELLM_API_KEY="$(<command that prints the key from your secret store>)"
just api
```

Whatever serves the models owns their start-up, the proxy and its secrets. The
`ml-experimentation` lab, a private repository, does it for a Mac: its `just app-setup rag` creates and migrates a database for this
application, and its `just app rag 8000` runs `just api` with the settings above.

## Document adapters

Storage validates filenames and atomically publishes files below a local root;
the GCS backend is not implemented yet. UTF-8 Markdown (BOM tolerated)
sections form linked parent/child chunks with bounded leaf token counts. Vertex
embeddings use `gemini-embedding-001` at 3072 dimensions by default. Vertex accepts one text
per request for this model; bounded concurrent calls preserve input order and
reject truncated or invalid vectors. Unit tests mock cloud calls.

Chunk sizes use LlamaIndex's tiktoken tokenizer, not Gemini's tokenizer, and
exclude the ancestor heading path added to embedding input. They do not guarantee
that every input fits Gemini's token limit; automatic truncation is disabled.
Headings deeper than six levels are accepted to match LlamaIndex's parsing
behavior, even though they are outside standard Markdown heading levels.

## Persistence

The SQLAlchemy repository supports documents, chunks and cosine prefix search.
Reads never load stored embeddings.

Liquibase owns the schema. `just migrate` provisions
`vector(RAG_EMBEDDING_DIMENSIONS)` (3072 by default) and waits for completion;
`docker compose up -d` applies migrations in the background. Configure the same
dimension in `.env` for migration and application. For standalone Liquibase, use
`update -Drag.embedding.dimensions=768`, for example. Keep that value on subsequent
runs: changing an applied migration parameter is not a data migration. Existing
vectors with a different width cause migration to fail without modifying them.
To change embedding width, provision a separate schema or database and reindex
retained source files; do not truncate vectors or clear migration checksums.

**One schema per embedding model.** `RAG_DB_SCHEMA` puts the RAG tables and their
migration history in a PostgreSQL schema of their own, so that several models share
one database without touching each other's vectors. It is empty by default: the
tables stay where the connection finds them, normally `public`.
`just migrate-external` creates the schema, then migrates it:

```bash
export RAG_DB_SCHEMA=embeddinggemma_2 RAG_EMBEDDING_DIMENSIONS=768
export LIQUIBASE_COMMAND_URL='jdbc:postgresql://<host>:<port>/<database>?sslmode=require'
export LIQUIBASE_COMMAND_USERNAME=<user>
export LIQUIBASE_COMMAND_PASSWORD="$(<command that prints the password from your secret store>)"
just migrate-external
```

Start the API with the same `RAG_DB_SCHEMA` and `RAG_EMBEDDING_DIMENSIONS`. To go
back to the other model, restore its settings: its tables were never changed. The
API refuses to start when the schema has not been migrated. pgvector must be
installed in `public`, where every schema finds it. `just migrate`, for the Docker
database, ignores `RAG_DB_SCHEMA`.

Run `just migrate` before starting the API. Startup validates the migrated
schema and never creates tables. A missing schema blocks startup; mismatched
vector dimensions block embedding operations while stored documents remain browsable.
Databases created by the ORM have no Liquibase history: use a fresh database and
reindex retained source files. `docker compose down -v` deletes **all local
database data** and is only suitable for a disposable database.

Integration tests require `RAG_TEST_DB_URL` and build the ORM tables in isolated
schemas. Liquibase tests additionally require `RAG_TEST_LIQUIBASE_CONTAINER`,
the PostgreSQL container name, and check the ORM tables match the migrated schema.

```bash
RAG_TEST_DB_URL=postgresql+asyncpg://rag_user:secret@127.0.0.1:15433/rag_db RAG_TEST_LIQUIBASE_CONTAINER=rag_postgres just test-integration
```

## RAG services

See the [RAG implementation overview](docs/RAG.md) for the indexing and retrieval flow.

`IndexationService` extracts, chunks, embeds and persists documents. Identical
indexed content is reused while the embedding provider, model and document prefix
are unchanged; indexing it again retains the document ID.
`InterrogationService` searches vectors and merges linked parent context.
HTTP and ADK callers commit before reporting success and close their sessions
on completion, errors or cancellation.

Use `async with service.indexing_document(...) as result:` or
`async with service.deleting_document(document_id):` and commit the database
transaction inside the context. These contexts compensate local source-file
changes if the operation or commit raises, including cancellation. Forced indexing
retains the stored source key and provenance. The lower-level `index_document()`
only compensates errors before it returns. Filesystem and PostgreSQL writes are
not a distributed transaction: process crashes, ambiguous commit outcomes and
failed compensation require reconciliation from retained sources and DB state.

## HTTP API and ADK tools

The local API and ADK interface are at <http://127.0.0.1:8000>; OpenAPI is at
<http://127.0.0.1:8000/docs>. Use `just api 7778` to select another port.

```bash
curl -F 'file=@docs/fixtures/gr20.md;type=text/markdown' \
  -F 'title=GR20 Randonnée' http://127.0.0.1:8000/rag/index
curl -H 'Content-Type: application/json' \
  -d '{"query":"main stages of the GR20","embedding_dimensions":768}' \
  http://127.0.0.1:8000/rag/search
```

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | HTTP availability |
| POST | `/rag/index` | Markdown upload: `file`, `title`, optional `force` |
| GET | `/rag/documents` | List with `limit` and `offset` |
| GET | `/rag/documents/{id}` | Document content and chunk metadata |
| POST | `/rag/search` | Cosine search, optional dimension/country filters |
| DELETE | `/rag/documents/{id}` | Delete document, chunks and stored source |

Identical indexed content returns `created=false`; `force=true`, or a change of
embedding provider, model or document prefix, regenerates its chunks while
retaining the document ID and source provenance. Search dimensions range from 128
up to the configured stored dimension; omitting the field uses the configured
dimension. `top_k` is 1–100; a zero similarity threshold disables
filtering. HTTP uploads do not expose custom country metadata.

The ADK agent exposes `index_document` (Markdown text and a title ending in
`.md` or `.markdown`) and `search_documents`. Unsafe filenames are rejected.
The file limit is `RAG_MAX_UPLOAD_BYTES` (5 MiB by default). Before multipart
parsing, `/rag/index` buffers at most that limit plus 64 KiB for multipart fields
and headers; it rejects larger bodies even without `Content-Length`. Other
routes, including ADK SSE, do not use this upload-specific buffer.
Errors return stable `error_code`, `message` and `details` fields: 400 for invalid
documents, 404 for unknown IDs, 409 for unindexed duplicates, 413 for document
limits, 502 for invalid embedding responses, 503 for an unavailable embedding
provider, an incompatible vector schema or documents embedded with another model,
504 for an embedding provider that does not answer in time and a generic 500 for
unexpected errors. ADK tools return the same error codes.
Existing framework validation errors retain their normal response.

## Continuous integration

Every PR and push to `main` runs Ruff, the full unit and real PostgreSQL/Liquibase
suite (skipped tests fail CI), Python package and Docker builds, and a dependency
audit. The database is disposable and uses a generated password. Tests do not
need cloud credentials; live embedding and agent evaluation remain separate
checks. The audit policy and any reviewed exceptions are recorded in
[`docs/dependency-security.md`](docs/dependency-security.md).

## Evaluation and examples

The [Bruno collection](docs/bruno) exercises a local setup (`just api` on a local LiteLLM proxy),
each request with assertions. `1-rag` covers the RAG API alone: health,
indexing of `docs/fixtures/gr20.md`, browsing and three searches at 768, 256
and 128 dimensions. `2-agent` opens a session and asks the agent a question it
answers from the indexed document. Open the folder in Bruno and pick the
`local` environment (port 8000), or run it from `docs/bruno`:

```bash
bru run 1-rag --env local
bru run 2-agent --env local
```

The searches assume a 768-dimensional database. `3-cleanup` deletes the
document whose ID it is given and is run separately: see its
[README](docs/bruno/README.md).

For answer-quality evaluation, see the [evaluation overview](eval/rag/correctness/OVERVIEW.md)
and [run instructions](eval/rag/correctness/RUN.md). A passing reference-answer
score does not itself prove retrieval occurred or establish general RAG quality.
