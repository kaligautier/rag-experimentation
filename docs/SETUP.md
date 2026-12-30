# Setup

From nothing to a first answer, with Gemma 4 and EmbeddingGemma 2 on your machine.

## 1. Serve the models

This repository starts no model. It calls one LiteLLM proxy that serves them:

| Role | Name on the proxy | Setting |
| --- | --- | --- |
| Agent | `gemma-4-12b` | `LITELLM_MODEL=openai/gemma-4-12b` |
| Embeddings | `embeddinggemma-2` | `RAG_EMBEDDING_MODEL=embeddinggemma-2` |
| [Domain of a question](RAG.md#let-a-model-choose-the-domain), optional | `julia-1` | `DOMAIN_ROUTER_MODEL=julia-1` |

Check the first two before going further. The second command must print `768`:

```bash
export LITELLM_API_BASE=http://127.0.0.1:4000/v1
export LITELLM_API_KEY="$(<command that prints the key from your secret store>)"
curl -s "$LITELLM_API_BASE/models" -H "Authorization: Bearer $LITELLM_API_KEY"
curl -s "$LITELLM_API_BASE/embeddings" -H "Authorization: Bearer $LITELLM_API_KEY" \
  -H 'Content-Type: application/json' -d '{"model":"embeddinggemma-2","input":["test"]}' \
  | python3 -c 'import json,sys; print(len(json.load(sys.stdin)["data"][0]["embedding"]))'
```

On macOS, the Keychain can be the secret store:
`security find-generic-password -a "$USER" -s <item name> -w`.

## 2. Configure the application

```bash
just install
cp .env.example .env
```

The defaults suit the names above and the Docker database. Change only what differs:

| Setting | Default | Change it when |
| --- | --- | --- |
| `LITELLM_API_BASE` | `http://127.0.0.1:4000/v1` | The proxy is elsewhere |
| `LITELLM_MODEL` | `openai/gemma-4-12b` | The proxy gives the agent model another name; keep `openai/` |
| `RAG_EMBEDDING_MODEL` | `embeddinggemma-2` | The proxy gives the embedding model another name |
| `RAG_DB_URL` | The Docker database | You use another PostgreSQL |
| `RAG_STORAGE_PATH` | `~/.local/share/rag-experimentation/storage` | You keep the original files elsewhere; choose a folder that is never cleaned, unlike `/tmp` |
| `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP` | `300`, `50` tokens | You want longer passages: raise the limit of the embedding server first, then [reindex](RAG.md#changing-the-settings) |
| `RAG_TOP_K` | `5` | The agent needs more, or fewer, passages |
| `RAG_SIMILARITY_THRESHOLD` | `0` (off) | You have chosen a threshold from the scores you observe |
| `DOMAIN_ROUTER_MODEL` | `julia-1` | Another model must [choose the domain](RAG.md#let-a-model-choose-the-domain) of each question; leave it empty for none |
| `DOMAIN_ROUTER_NOT_COVERED_KEYWORDS` | `cuisine, sport, météo, histoire, santé, argent, jardinage, animaux` | A domain is about one of these subjects: remove it from the list; leave the setting empty to always choose a domain |
| `DOMAIN_ROUTER_THRESHOLD` | `0.95` | You have measured another probability from which this choice can be trusted; below it, the question is `OOD` |
| `ALLOWED_HOSTS` | Empty | The API runs without `ADK_API_TOKEN` and is reached under another name than `localhost`: see [Docker](#docker-and-access-to-the-api) |
| `DEV_UI` | `false`; `just api` sets `true` | You want the chat of `/dev-ui` elsewhere: see [Docker](#docker-and-access-to-the-api) |

Export `LITELLM_API_KEY`, `ADMIN_API_TOKEN` and real database passwords in the shell that starts the
API, never in `.env`. An exported variable wins over the file.

**If you used `/tmp/rag_storage`**, the former default, stop the API and copy the
originals. The database holds relative paths, so nothing else changes:

```bash
mkdir -p ~/.local/share/rag-experimentation/storage
cp -Rn /tmp/rag_storage/. ~/.local/share/rag-experimentation/storage/
```

Then set `RAG_STORAGE_PATH=~/.local/share/rag-experimentation/storage` in your `.env`: a
copy of the old example still names `/tmp`.

`just run` ignores this setting and keeps the originals of the container in the Docker
volume `rag_storage`. Build the image again with `just build` before its first use.

The image itself keeps the originals in `/app/storage`. If you start it another way, mount
a volume there, or they are lost with the container. With a read-only root file system
(`--read-only`), the volume is required, and the server also needs `--tmpfs /tmp`.

## 3. Prepare the database

**Docker database of this repository**, the default:

```bash
docker compose up -d postgres
just migrate
```

**Another PostgreSQL**, where the `vector` extension (pgvector) 0.7 or later is available:

```bash
export PGSSLROOTCERT=/absolute/path/to/ca.pem
export RAG_DB_URL="$(<command that prints postgresql+asyncpg://user:password@host:port/database?ssl=verify-full>)"
export LIQUIBASE_COMMAND_URL='jdbc:postgresql://<host>:<port>/<database>?sslmode=verify-full&sslrootcert=/liquibase/postgres-ca.pem'
export LIQUIBASE_COMMAND_USERNAME=<user>
export LIQUIBASE_COMMAND_PASSWORD="$(<command that prints the password from your secret store>)"
just migrate-external
```

`PGSSLROOTCERT` is the CA certificate that your provider lets you download; for a server
with a public certificate, it is the bundle of your system, such as `/etc/ssl/cert.pem`.
The API reads it, and the migration finds it in its container at the path of the URL above.
On macOS, keep it in your home folder (`cp /etc/ssl/cert.pem ~/postgres-ca.pem`): Docker
does not read `/etc` there, and Colima reads nothing outside your home folder.

With `verify-full`, the connection checks the certificate and the name of the server. With
`require`, it is encrypted but any server can answer it, and receive the password and the
documents: the API then logs a warning when it starts.

If the server allows few connections, set `RAG_DB_POOL_SIZE=3` and
`RAG_DB_MAX_OVERFLOW=2`. The migration runs in a container: for a PostgreSQL on this
machine, use the host `host.docker.internal` with Docker Desktop, or
`just migrate-external host` on Linux.

Both commands can be run again: they apply only what is missing. They also convert a
table whose vectors have another width, and **delete the documents it holds**: see
[Database](RAG.md#database).

Stop the API before you migrate a database it uses, and start it again with the code
that came with the migration.

## 4. Start, index and ask

```bash
just api          # or `just api 8012` when port 8000 is taken
```

In another terminal, with the same port:

```bash
API=http://127.0.0.1:8000
curl -F 'file=@docs/fixtures/gr20.md;type=text/markdown' -F 'title=GR20 Randonnée' "$API/rag/index"
curl -X POST -H 'Content-Type: application/json' -d '{}' "$API/apps/root/users/me/sessions/first"
curl -H 'Content-Type: application/json' "$API/run" -d '{
  "app_name": "root", "user_id": "me", "session_id": "first",
  "new_message": {"role": "user", "parts": [{"text": "Quel est le point culminant du GR20 ?"}]}
}'
```

The answer must say Monte Cinto, 2 706 m, and the events must hold a call to
`search_documents`. The [Bruno collection](bruno/README.md) checks the same with
assertions, and `/dev-ui` offers a chat in the browser.

Your own documents are UTF-8 Markdown files, uploaded one per request. Headings
matter: each section becomes a passage, embedded with the titles above it.

To correct a document, replace it under its ID, listed by `GET /rag/documents`. A second
upload to `/rag/index` would keep both versions:

```bash
curl -X PUT -F 'file=@corrected.md;type=text/markdown' "$API/rag/documents/<id>"
```

## See what happened for a question

The Trace tab of `/dev-ui` shows every model call made for a question and the steps of
the search, with their duration:

| Span | Call or step |
| --- | --- |
| `classify <model>` | Choice of the [domain](RAG.md#let-a-model-choose-the-domain), with the label and its probability |
| `generate_content <model>` | Each call of the agent to its model |
| `execute_tool <tool>` | Each tool |
| `rag.search` | The whole search: its settings, the number of passages and the best similarity, never the question |
| `embeddings <model>` | The question, embedded for the search: how many texts, never the texts |
| `rag.vector_search` | The query to pgvector |
| `rag.merge_parents` | Passages replaced by their section, when the search is hierarchical |

By default, the spans hold no prompt. Set
`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=SPAN_ONLY` before you start the API to
add what each model read and answered, and what each tool received and returned.

`/dev-ui` forgets the traces when the API stops. To keep, search and replay them, start
[Phoenix](https://arize.com/docs/phoenix) in another terminal, then the API:

```bash
just traces       # http://127.0.0.1:6006
export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://127.0.0.1:6006/v1/traces
export OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=SPAN_ONLY
just api
```

The traces then hold the questions and the passages: keep Phoenix on your machine. They
stay in the `phoenix_data` volume. The Docker image of the API cannot send traces: the
exporter is a development dependency.

## Docker and access to the API

`just build` builds the image, and `just run` starts it on `127.0.0.1:8000` with the
`LITELLM_`, `RAG_` and `DOMAIN_ROUTER_` settings of your shell.

Without a token, the API only answers to requests sent to `localhost`, `127.0.0.1` or
`[::1]`, whatever the port. Any other name gets a 403 `HOST_NOT_ALLOWED`, except on
`/health` and `/version`. A web page that you visit could otherwise point its own name at
your machine, and read your documents through your browser. If you reach the API under
another name, such as `host.docker.internal` from a container, add it:

```bash
export ALLOWED_HOSTS=host.docker.internal,rag.example.com
```

This check stops web pages, not people: it does not replace a token.

The API has no user accounts. Whoever reaches it can read the conversations, search and
delete the documents, and use your proxy key through the agent. Before you open it to a
network, export a token, or put a proxy that authenticates in front, with the names it
sends in `ALLOWED_HOSTS`:

```bash
export ADK_API_TOKEN="$(<command that prints the token from your secret store>)"
curl -H "Authorization: Bearer $ADK_API_TOKEN" "$API/rag/documents"
```

Every route then asks for the token, except `/health` and `/version`. Keep `DEV_UI` off
there: it also serves debug routes that show the content of every conversation, and its
chat cannot send the token.

### The admin token

The routes under `/rag/admin`, which create, describe and delete the domains, need a token
of their own. The agent can also create a domain without this token, once the user
[approves it](RAG.md#approve-what-the-agent-writes), but never delete one.
The routes stay closed until you export a token and restart the API:

```bash
export ADMIN_API_TOKEN="$(<command that prints the token from your secret store>)"
curl -H "X-Admin-Token: $ADMIN_API_TOKEN" -H 'Content-Type: application/json' \
  "$API/rag/admin/domains" -d '{"name":"gr20"}'
```

Choose another value than `ADK_API_TOKEN`. When both are set, send both headers. In
`/docs`, the "Authorize" button sends the admin token.

## Images and voice notes

EmbeddingGemma 2 also reads images and sounds, but its weights for them are a second
file. With llama.cpp, start the embedding server with both:

```bash
llama-server -m embeddinggemma-2-Q8_0.gguf --mmproj mmproj-embeddinggemma-2-Q8_0.gguf \
  --embedding --alias embeddinggemma-2 --port <port>
```

A voice note then lasts 20 seconds at most: sounds take 25 tokens per second, and
llama.cpp reads 512 at once. For longer ones, raise `--batch-size` and `--ubatch-size`.

Index and search as for a text, with `media_type` to keep one medium:

```bash
curl -F 'file=@docs/fixtures/campsite.png' -F 'title=Campsite' "$API/rag/index"
curl -F 'file=@docs/fixtures/water-advice.wav' -F 'title=Water advice' "$API/rag/index"
curl -H 'Content-Type: application/json' "$API/rag/search" \
  -d '{"query":"a tent below the mountains","media_type":"image"}'
```

## When something fails

| Symptom | Fix |
| --- | --- |
| The API stops at start-up and names a setting | Correct that setting; the message never shows its value |
| The API stops at start-up: `RAG schema not found or out of date` | Run the migration of step 3 |
| The migration says that a view depends on a column | Drop that view, migrate, then create it again on the current columns |
| The migration stops at `No column replaces these metadata keys` | Nothing was changed. Save these values elsewhere, or add a column for them, before you remove them from the JSON |
| The migration does not find `db.changelog-master.yaml` | Docker cannot read this folder. With Colima, keep the repository in your home folder |
| The migration cannot connect to `127.0.0.1` | In its container, that is the container itself: see step 3 |
| 503 `EMBEDDING_UNAVAILABLE` | Start the proxy, or correct `LITELLM_API_BASE` |
| 503 `EMBEDDING_SCHEMA_MISMATCH` | The tables were made for another width: run the migration, then index the files again. If the message names another model, send `POST /rag/reindex` |
| 403 `ADMIN_REQUIRED` | Export [`ADMIN_API_TOKEN`](#the-admin-token), restart the API, and send the token in `X-Admin-Token` |
| 409 `SOURCE_MISSING` or `SOURCE_ALTERED` | Copy the originals to `RAG_STORAGE_PATH` (step 2), or upload the file again with `force=true` |
| 502 `EMBEDDING_ERROR` with `upstream_status: 500` | Start the embedding server; if it refuses long texts, lower `RAG_CHUNK_SIZE` or raise its limit (llama.cpp: `--batch-size` and `--ubatch-size`) |
| 502 `EMBEDDING_ERROR` on an image or a voice note | The embedding server runs without `--mmproj`, or the voice note is too long: see [Images and voice notes](#images-and-voice-notes) |
| 500 `CONFIGURATION_ERROR` about truncation | Turn truncation off where the model is served, or lower `RAG_CHUNK_SIZE` |
| The logs say `No domain chosen` after each question | The model of `DOMAIN_ROUTER_MODEL` does not answer: start it, or leave the setting empty. Until then, the agent searches every document |
| The agent searches the wrong domain | Look at `domain_router` in the State tab of `/dev-ui`, then [change the keywords](RAG.md#let-a-model-choose-the-domain) of the domains or the model |
| The agent answers without searching | Look for `search_documents` in the events of `/run`. Small models skip tools more often: serve a larger one |
