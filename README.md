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

The existing API listens on http://127.0.0.1:8000. RAG models, ports, typed errors
and settings are defined in `src/app/services/rag/models.py`, `src/app/ports/rag`,
`src/app/utils/error.py` and `src/app/config/settings.py`. Dependencies and the
lockfile are updated together. The optional local PostgreSQL container uses
127.0.0.1:15433 (`docker compose up -d postgres`).

## Gemma 4 and local models

By default the agent uses Gemini and the embeddings use `gemini-embedding-001`,
both on Vertex AI. Two independent settings replace them.

**Agent model through LiteLLM.** `just install-local` adds the `litellm` extra.
Then set `LITELLM_MODEL`; `MODEL` is ignored while it is set.

| Target | Settings |
| --- | --- |
| Local server (llama.cpp, Ollama, vLLM) | `LITELLM_MODEL=openai/local`, `LITELLM_API_BASE=http://127.0.0.1:8081/v1` |
| Gemma 4 on Vertex AI | `LITELLM_MODEL=vertex_ai/google/gemma-4-26b-a4b-it-maas` (uses `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` and Google ADC) |

The local route was exercised with Gemma 4 12B (Q4_0) on llama.cpp, tool calls
included. The Vertex route is configured as LiteLLM documents it and has not been
called from this repository.

**Local embeddings.** `RAG_EMBEDDING_PROVIDER=local` sends one text per request to
an OpenAI-compatible `/embeddings` endpoint (`RAG_EMBEDDING_API_BASE`). The
defaults fit EmbeddingGemma 2: 768 dimensions, the query prefix
`task: search result | query: ` and the document prefix `title: none | text: `
(`RAG_EMBEDDING_QUERY_PREFIX`, `RAG_EMBEDDING_DOCUMENT_PREFIX`). A search with
fewer dimensions keeps the start of the vector and normalizes it again, which is
only valid for models trained with Matryoshka Representation Learning.

Vectors from two models are not comparable, and the column width differs (768
instead of 3072). Follow the rule in Persistence: provision a separate database,
migrate it with `RAG_EMBEDDING_DIMENSIONS=768`, point `RAG_DB_URL` to it and
index the source files again.

```bash
just install-local
LOCAL_LLM_GGUF=/path/to/gemma-4-12B-it-Q4_0.gguf just local-llm            # port 8081
LOCAL_EMBEDDING_GGUF=/path/to/embeddinggemma-2-Q8_0.gguf just local-embeddings  # port 8090
just api-local 8000   # sets the settings above, 768 dimensions
```

**Behind a LiteLLM proxy, local or remote.** One proxy can serve both the agent
and the embeddings. Four settings select it, wherever it runs:

| Setting | Local lab | Remote proxy |
| --- | --- | --- |
| `LITELLM_API_BASE` | `http://127.0.0.1:4000/v1` | `https://<your-proxy>/v1` |
| `LITELLM_MODEL` | `openai/actif` | `openai/<model name on the proxy>` |
| `RAG_EMBEDDING_PROVIDER` | `litellm` | `litellm` |
| `RAG_EMBEDDING_MODEL`, `RAG_EMBEDDING_DIMENSIONS` | `embeddinggemma-2`, `768` | the proxy's embedding model and its width |

`RAG_EMBEDDING_PROVIDER=litellm` sends the embeddings to `LITELLM_API_BASE` with
`LITELLM_API_KEY`, so the address and the key are set once. `LITELLM_API_KEY` is
a secret: export it from a secret store when starting the API, never write it
in a file. `RAG_DB_URL` must point to a database migrated at the same width.
With these settings in the environment, start the API with:

```bash
LITELLM_API_KEY="$(<command that prints the key from your secret store>)" just api-litellm 8000
```

`just api-lab` is the same thing prewired for the local lab: it reads the proxy
key from the macOS keychain (item `llm-lab-litellm-master-key`, or
`LITELLM_KEYCHAIN_ITEM`), stores the data in the lab's PostgreSQL (pgvector), in
a database of its own at 768 dimensions, and keeps source files under
`~/.local/share/rag-experimentation/lab-storage`. The database password comes
from the keychain item `llm-lab-pg-password`.

```bash
just install-local
just lab-db          # once: creates the rag_local database and migrates it at 768 dimensions
just api-lab 8000    # agent on openai/actif, embeddings on embeddinggemma-2
just lab-check 8000  # in another terminal: indexes docs/fixtures/gr20.md and searches it
```

**Gemma 4 on Vertex AI with local embeddings.** The agent model stays in the
cloud while documents and questions are embedded on the machine; only the
embedding server runs locally. `GOOGLE_CLOUD_PROJECT` and
`GOOGLE_CLOUD_LOCATION` must name a project and a region where the Gemma 4
model is enabled.

```bash
LOCAL_EMBEDDING_GGUF=/path/to/embeddinggemma-2-Q8_0.gguf just local-embeddings  # port 8090
just api-vertex-gemma 8000   # LITELLM_MODEL defaults to vertex_ai/google/gemma-4-26b-a4b-it-maas
```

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
To change embedding width, provision a separate database and reindex retained
source files; do not truncate vectors or clear migration checksums.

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
indexed content is reused; forced indexing retains the document ID.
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
  -d '{"query":"étapes principales GR20","embedding_dimensions":768}' \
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

Identical indexed content returns `created=false`; `force=true` regenerates its
chunks while retaining the document ID and source provenance. Search dimensions
range from 128 up to the configured stored dimension; omitting the field uses
the configured dimension. `top_k` is 1–100; a zero similarity threshold disables
filtering. HTTP uploads do not expose custom country metadata.

The ADK agent exposes `index_document` (Markdown text and a title ending in
`.md` or `.markdown`) and `search_documents`. Unsafe filenames are rejected.
The file limit is `RAG_MAX_UPLOAD_BYTES` (5 MiB by default). Before multipart
parsing, `/rag/index` buffers at most that limit plus 64 KiB for multipart fields
and headers; it rejects larger bodies even without `Content-Length`. Other
routes, including ADK SSE, do not use this upload-specific buffer.
Errors return stable `error_code`, `message` and `details` fields: 400 for invalid
documents, 404 for unknown IDs, 409 for unindexed duplicates, 413 for document
limits, 502 for invalid embedding responses, 503 for incompatible vector schema
and a generic 500 for unexpected errors. ADK tools return the same error codes.
Existing framework validation errors retain their normal response.

## Continuous integration

Every PR and push to `main` runs Ruff, the full unit and real PostgreSQL/Liquibase
suite (skipped tests fail CI), Python package and Docker builds, and a dependency
audit. The database is disposable and uses a generated password. Tests do not
need cloud credentials; live embedding and agent evaluation remain separate
checks. The audit policy and any reviewed exceptions are recorded in
[`docs/dependency-security.md`](docs/dependency-security.md).

## Evaluation and examples

The [Bruno collection](docs/bruno) exercises the local setup (`just api-lab`),
each request with assertions. `1-rag` covers the RAG API alone: health,
indexing of `docs/fixtures/gr20.md`, browsing and three searches at 768, 256
and 128 dimensions. `2-agent` opens a session and asks the agent a question it
answers from the indexed document. Open the folder in Bruno and pick the
`local` environment (port 8000), or run it from `docs/bruno`:

```bash
bru run 1-rag --env local
bru run 2-agent --env local
```

The searches assume a 768-dimensional database. `3-nettoyage` deletes the
indexed document and is run separately.

For answer-quality evaluation, see the [evaluation overview](eval/rag/correctness/OVERVIEW.md)
and [run instructions](eval/rag/correctness/RUN.md). A passing reference-answer
score does not itself prove retrieval occurred or establish general RAG quality.
