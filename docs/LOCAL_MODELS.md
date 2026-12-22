# Local RAG: Gemma 4 and EmbeddingGemma 2

This guide runs the whole RAG on models served on your machine: Gemma 4 answers,
EmbeddingGemma 2 embeds the documents and the questions. No request goes to Google
Cloud. The [README](../README.md#litellm-gemma-4-and-other-models) describes every
setting; this page gives the steps in order.

```
question ─► API (just api) ─► agent ─────────► LiteLLM proxy ─► Gemma 4
                               │                     ▲
                               └► search_documents ──┴────────► EmbeddingGemma 2
                                        │
                                        └► PostgreSQL + pgvector, vectors of 768 values
```

## 1. Serve the models

This repository starts no model. You need one OpenAI-compatible address, normally a
LiteLLM proxy, that serves both. The names below are the ones used in this guide:

| Role | Name on the proxy |
| --- | --- |
| Agent | `active` (Gemma 4 12B) |
| Embeddings | `embeddinggemma-2` |

With llama.cpp, start the embedding server with `--batch-size 2048 --ubatch-size 2048`.
Its default refuses texts of more than 512 tokens, and a document with a longer
section then fails to index.

Check both models before going further. The second command must print `768`:

```bash
export LITELLM_API_BASE=http://127.0.0.1:4000/v1
export LITELLM_API_KEY="$(<command that prints the key from your secret store>)"
curl -s "$LITELLM_API_BASE/models" -H "Authorization: Bearer $LITELLM_API_KEY"
curl -s "$LITELLM_API_BASE/embeddings" -H "Authorization: Bearer $LITELLM_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"embeddinggemma-2","input":["test"]}' \
  | python3 -c 'import json,sys; print(len(json.load(sys.stdin)["data"][0]["embedding"]))'
```

On macOS, the Keychain can be the secret store:
`security find-generic-password -a "$USER" -s <item name> -w`.

## 2. Configure the application

```bash
just install
cp .env.example .env
```

In `.env`, replace the lines of the same name with these. The prefixes end with a
space: keep the quotes.

```bash
# Required by the settings, not called in this setup.
GOOGLE_CLOUD_PROJECT=local
GOOGLE_CLOUD_LOCATION=global

LITELLM_API_BASE=http://127.0.0.1:4000/v1
LITELLM_MODEL=openai/active

RAG_EMBEDDING_PROVIDER=litellm
RAG_EMBEDDING_MODEL=embeddinggemma-2
RAG_EMBEDDING_DIMENSIONS=768
RAG_EMBEDDING_QUERY_PREFIX="task: search result | query: "
RAG_EMBEDDING_DOCUMENT_PREFIX="title: none | text: "
RAG_SIMILARITY_THRESHOLD=0

RAG_DB_SCHEMA=embeddinggemma_2
```

Similarity scores differ between embedding models: start without a threshold, then
choose one from the scores you observe.

Do not write `LITELLM_API_KEY` or a real database password in the file: export them
in the shell that starts the API. An exported variable wins over `.env`.

## 3. Prepare the database

The vectors have 768 values. They cannot share a table with the 3072 values of
`gemini-embedding-001`, so `RAG_DB_SCHEMA` gives them their own tables, next to
those of any other model. `just migrate-external` creates them and can be run again.

**With the Docker database of this repository:**

```bash
docker compose up -d postgres
export LIQUIBASE_COMMAND_URL=jdbc:postgresql://host.docker.internal:15433/rag_db
export LIQUIBASE_COMMAND_USERNAME=rag_user LIQUIBASE_COMMAND_PASSWORD=secret
just migrate-external
```

`host.docker.internal` is this machine, seen from the container that runs the
migration. On Linux, use `127.0.0.1` and `just migrate-external host` instead. Do
not run `just migrate`: it prepares the 3072-value tables.

**With another PostgreSQL**, managed or shared: pgvector must be installed in its
`public` schema, and the role must be allowed to create a schema.

```bash
export RAG_DB_URL="$(<command that prints postgresql+asyncpg://user:password@host:port/database?ssl=require>)"
export LIQUIBASE_COMMAND_URL='jdbc:postgresql://<host>:<port>/<database>?sslmode=require'
export LIQUIBASE_COMMAND_USERNAME=<user>
export LIQUIBASE_COMMAND_PASSWORD="$(<command that prints the password from your secret store>)"
just migrate-external
```

If the server allows few connections, also set `RAG_DB_POOL_SIZE=3` and
`RAG_DB_MAX_OVERFLOW=2`.

## 4. Start, index and ask

```bash
just api          # or `just api 8012` when port 8000 is taken
```

In another terminal:

```bash
API=http://127.0.0.1:8000
curl -F 'file=@docs/fixtures/gr20.md;type=text/markdown' -F 'title=GR20 Randonnée' "$API/rag/index"
curl -H 'Content-Type: application/json' -d '{"query":"point culminant du GR20","top_k":3}' "$API/rag/search"

curl -X POST -H 'Content-Type: application/json' -d '{}' "$API/apps/root/users/me/sessions/first"
curl -H 'Content-Type: application/json' "$API/run" -d '{
  "app_name": "root", "user_id": "me", "session_id": "first",
  "new_message": {"role": "user", "parts": [{"text": "Quel est le point culminant du GR20 ?"}]}
}'
```

The answer must say Monte Cinto, 2 706 m, and the events must hold a call to
`search_documents`. The [Bruno collection](bruno/README.md) runs the same checks with
assertions. The agent can also be used in a browser, at `/dev-ui` on the API.

## 5. Add your own documents

Upload UTF-8 Markdown files with `POST /rag/index`, one per request. Headings matter:
each section becomes a passage, embedded with the titles above it. Uploading the same
file again changes nothing, unless the embedding model or its prefix changed.

The agent answers only from what it finds, and says so when the documents do not hold
the answer. Its instruction is
[`agent_instruction.j2`](../src/app/instructions/templates/agent_instruction.j2).

## Going back to Gemini

Restore the values of `.env.example`, and remove `LITELLM_MODEL` and `RAG_DB_SCHEMA`.
The tables of each model stay as they were.

## When something fails

| Symptom | Cause and fix |
| --- | --- |
| The API stops at start-up: `RAG schema not found` | The schema was not migrated: `just migrate-external` with the same `RAG_DB_SCHEMA` |
| The API stops at start-up and names a setting | That setting is missing or invalid; the message never shows its value |
| 503 `EMBEDDING_SCHEMA_MISMATCH` | `RAG_EMBEDDING_DIMENSIONS` is not the width of the tables, or `RAG_DB_SCHEMA` names the tables of another model |
| 503 `EMBEDDING_UNAVAILABLE` | The proxy is not running, or `LITELLM_API_BASE` is wrong |
| 502 `EMBEDDING_ERROR` with `upstream_status: 500` | The proxy runs but the embedding server does not, or it refuses a text that is too long |
| Log: `The embedding server refuses texts of RAG_CHUNK_SIZE` | Short sections still index. Raise the limit where the model is served (step 1), or lower `RAG_CHUNK_SIZE` and `RAG_CHUNK_OVERLAP` below it, with room for the titles |
| 500 `CONFIGURATION_ERROR` about truncation | The server cuts long texts without saying so: turn truncation off, or lower `RAG_CHUNK_SIZE` |
| Migration: `Connection refused` on `127.0.0.1` | In the migration container, that is the container itself: use `host.docker.internal` |
| The agent answers without searching | Look for `search_documents` in the events of `/run`. Small models skip tools more often: try a larger one |
