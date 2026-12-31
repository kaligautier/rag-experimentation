# How the RAG works

The HTTP API and the agent's tools share the same services. [Setup](SETUP.md) gives
the commands; this page explains what they do.

## Indexing

1. `POST /rag/index`, or the agent's `index_document` tool once
   [approved](#approve-what-the-agent-writes), receives a UTF-8 Markdown file and stores it
   under `RAG_STORAGE_PATH` (`~/.local/share/rag-experimentation/storage`). Windows line
   ends are read as the others.
2. The file is split by headings; a `#` line inside a code block is not one. A section
   longer than `RAG_CHUNK_SIZE` tokens (300) is cut into smaller chunks, linked to their
   parent section.
3. EmbeddingGemma 2 turns each chunk, preceded by the titles above it, into a vector.
4. The document, its chunks and their vectors are saved in one transaction.

In a section that is too long, a code block or a table stays whole when one chunk can hold
it. Longer code is cut between two functions, else at a blank line, else between two lines,
and every part keeps its fences and its language. A longer table is cut between two rows,
and every part repeats the column names. A short text before a block, up to
`RAG_CHUNK_OVERLAP` tokens (50), is repeated with it when there is room.

An image (`.png`, `.jpg`) or a voice note (`.wav`, `.mp3`) is one chunk. Its vector comes
from the file itself, sent whole to EmbeddingGemma 2: there is no caption and no
transcription. The chunk's text is the title of the upload, only there to be displayed.

Uploading the same content again changes nothing, unless its index is
[stale](#changing-the-settings). `force=true` rebuilds the chunks and keeps the document
ID.

## Correcting a document

Send the corrected file with `PUT /rag/documents/{id}`. The document keeps its ID and,
unless you send another one, its title. Its chunks, its vectors and its original file are
replaced. If anything fails before the end, the old version stays whole.

`POST /rag/index` never replaces a document: another content is another document, because
two different files can have the same name. Uploading a correction there leaves the old
version searchable next to the new one.

A `PUT` of the same content rebuilds the document only if its index is stale. It also puts
the original file back when the stored one is missing or altered.

## Changing the settings

Each document records how it was indexed: embedding model and prefix, `RAG_CHUNK_SIZE`,
`RAG_CHUNK_OVERLAP`, and the version of the chunker. Its index is stale when one of them
is no longer the current one, or was never recorded. An image or a voice note is never
cut, so only the embedding settings count.

- `POST /rag/reindex` rebuilds the stale documents one by one from their originals, and
  answers `reindexed`, `up_to_date` or `failed` for each, with the `error_code` and the
  message of a failure. A failed document, such as one too slow to embed, keeps its old
  index. The request stops with an error only when the embedding service is unavailable,
  cuts long texts, or refuses or does not answer in time even a short text; send it again
  to do the rest.
- `POST /rag/documents/{id}/reindex` rebuilds one document, stale or not.

Restart the API after changing a setting, then reindex. Meanwhile, documents cut with
other settings stay searchable; those of another embedding model block the search.

## Search

1. EmbeddingGemma 2 turns the question into a vector.
2. pgvector ranks the chunks by cosine similarity and keeps the best `RAG_TOP_K`.
3. When most chunks of a section match, the whole section replaces them.

`media_type` keeps one medium: `text`, `image` or `audio`. Without it, all of them are
ranked together, but a score does not mean the same for each: a text on a close subject
can come before the image or the sound that answers. With the sample files, "How much
water should I carry?" gives 0.75 to the passage on water treatment and 0.73 to the voice
note that says three litres.

`embedding_dimensions`, from 128 to 768, compares only the start of the vectors.
EmbeddingGemma is trained for this (Matryoshka Representation Learning). Below 768, it
needs pgvector 0.7 or later.

The agent calls `search_documents` before it answers a question about facts, uses only
the passages it receives, names the document, and says so when the documents do not
hold the answer. It searches texts only, because it cannot see an image or hear a voice
note. The tool takes `query` and `top_k`, and returns only the document title, the section
(`/GR20/Conseils Pratiques/Refuges`) and the text of each passage: the identifiers,
scores and other options of `POST /rag/search` would fill the context of a small model.
Its instruction is
[`agent_instruction.j2`](../src/app/instructions/templates/agent_instruction.j2).

When you ask it which documents are indexed, the agent calls `list_documents` instead. It
gets the number of documents and the titles of the 100 newest, grouped by
[domain](#domains), images and voice notes included. Name a domain in your question to list
its documents only. `GET /rag/documents` gives their other details, and the older ones.

## Domains

Documents on several subjects can share the database without mixing in the answers. Create
a domain with the [admin token](SETUP.md#the-admin-token), name it when you upload a
document, then search one domain at a time:

```bash
API=http://127.0.0.1:8000
curl -H "X-Admin-Token: $ADMIN_API_TOKEN" -H 'Content-Type: application/json' \
  "$API/rag/admin/domains" -d '{"name":"gr20","keywords":"randonnée, montagne, Corse"}'
curl -F 'file=@docs/fixtures/gr20.md;type=text/markdown' -F 'title=GR20 Randonnée' \
  -F 'domain=gr20' "$API/rag/index"
curl -H 'Content-Type: application/json' "$API/rag/search" \
  -d '{"query":"point culminant","domain":"gr20"}'
```

- A domain is a name of up to 50 letters, digits and hyphens, such as `python-ia`, stored
  in lowercase. `GET /rag/domains` lists them, with their numbers of documents and chunks.
- Its `keywords` are optional and hold up to 100 characters. They only serve the model that
  [chooses the domain](#let-a-model-choose-the-domain) of a question. `PATCH /rag/admin/domains/{name}` changes them, and
  `null` removes them.
- An upload, a search or a list that names an unknown domain is refused with
  `DOMAIN_NOT_FOUND`: a misspelling never passes for an empty domain.
- `DELETE /rag/admin/domains/{name}` deletes a domain once it holds no document. Before
  that, it answers `DOMAIN_NOT_EMPTY`: delete its documents, or move them.
- The filter applies before the ranking: `top_k` passages come from the domain, however
  close the others are.
- Without `domain`, a search covers every document. One that names no domain is found only
  this way.
- A file belongs to one domain. Uploading it again with another `domain` moves it, without
  a new embedding unless its index is stale. Without `domain`, an upload, a `PUT` or a
  reindexing leaves it where it is.

For the agent, the domain belongs to the conversation. Whoever opens the session sets it in
its state:

```bash
curl -H 'Content-Type: application/json' "$API/apps/root/users/me/sessions" \
  -d '{"session_id":"hiking","state":{"domain":"gr20"}}'
```

In `/dev-ui`, press `+` beside the message, choose "Update state", type
`{"domain":"gr20"}` and save. An empty domain, `""`, removes the limit.

The agent then searches this domain only, lists its documents only, and adds documents to
it. Without a domain, it uses all of them; with an unknown one, its tools return
`DOMAIN_NOT_FOUND`. For a search or an upload, the model is not told and cannot choose: a
small one could pick the wrong domain, and then say that the documents do not hold the
answer.

It can only choose what `list_documents` lists:

| Domain of the conversation | Domain in the question | Documents listed |
| --- | --- | --- |
| None | None | All of them |
| None | `python-ia` | Those of `python-ia` |
| `gr20` | None, or `gr20` | Those of `gr20` |
| `gr20` | `python-ia` | None: the tool answers that the conversation is limited to `gr20` |

The domain that a model [chose for the question](#let-a-model-choose-the-domain) never
limits this list.

Ask the agent which domains exist, or to create one: it calls `list_domains` or
`create_domain`. This creation needs [your approval](#approve-what-the-agent-writes) but no
admin token, so whoever can talk to the agent can add an empty domain. Deleting one stays on
the admin route. A new domain changes nothing
for the conversation: set it in the state before you ask the agent to index a document into
it. The agent says in which domain a document went.

### Let a model choose the domain

When a conversation has no domain, a model reads each question before the agent and
chooses the one to search. `DOMAIN_ROUTER_MODEL` names this model; restart the API after a
change:

| `DOMAIN_ROUTER_MODEL` | What answers |
| --- | --- |
| `julia-1` (default) | A decision model, by its name on the proxy (route `/v1/systemone`) |
| `openai/gemma-4-12b` | A chat model, which is asked for a probability per domain |
| Empty | No model: a conversation without a domain searches every document |

Give each domain one to three keywords in the language of the questions. Julia-1 chooses
worse from a sentence, and only has the name of a domain without keywords:

```bash
curl -X PATCH -H "X-Admin-Token: $ADMIN_API_TOKEN" -H 'Content-Type: application/json' \
  "$API/rag/admin/domains/python-ia" \
  -d '{"keywords":"programmation, Python, intelligence artificielle"}'
```

- The model chooses among the domains that hold documents. With fewer than two, it is not
  asked.
- Below `DOMAIN_ROUTER_THRESHOLD` (`0.95`), the domain of the question is `OOD`, for "out of
  domain", and the search covers every document. No domain can be called `ood`.
- The model can also answer that no domain covers the subject. The domain of the question is
  then `hors-sujet`, a reserved name too, and the search still covers every document: the
  agent says itself that they do not hold the answer. `DOMAIN_ROUTER_NOT_COVERED_KEYWORDS`
  lists these subjects. Remove one from the list when a domain covers it.
- When the model fails or takes more than 5 seconds, the search also covers every document,
  and the state holds the error instead.
- A domain set in the session's state always wins, and the model is not asked.
- The choice limits the first search of the question. The agent searches again when the
  passages do not hold the answer, and that search covers every document: it can still find
  what a wrong choice hid, or a document that names no domain.
- The choice never decides where a document is stored, nor which ones are listed.
- To check a choice, open the State tab of `/dev-ui`: `domain_router` holds the domain of
  the question, `OOD` or `hors-sujet`, the model's answer and its probability. The logs
  have them too, never the question. The Trace tab shows the call to the model: see
  [Setup](SETUP.md#see-what-happened-for-a-question).
- The evaluation suites run the agent without this choice.

**Known limits.** On 48 short questions in French about hiking or Python, with keywords,
Julia-1 found the domain of 41. It can be sure and wrong, which hides the right passages
from the first search: at 0.8 or more, 3 choices out of 38 were wrong, and a later question
got the wrong domain at 0.93. Hence the high threshold, which costs little: with both
domains loaded, a search of every document put the right one first for 18 questions out of
18. Measure again after adding a domain. In an earlier test of 16 questions, 3 of them
about neither, Gemma 4 made no mistake, in about 1.1 seconds instead of 0.03.

The answer `hors-sujet` makes Julia-1 more careful. At 0.95, without and with it:

| Questions | Without | With |
| --- | --- | --- |
| The 48 above, in the right domain | 28 | 19 |
| The 48 above, in the wrong one | 1 | 1 |
| 9 harder ones about the GR20, in the wrong domain | 4 | 0 |
| 44 about neither subject, `hors-sujet` | 0 | 17 |

It also calls 3 real questions `hors-sujet`, such as "Quel budget prévoir ?". That is why
this answer does not stop the search.

## Embeddings

EmbeddingGemma expects a prefix before each text, which the application adds:
`task: search result | query: ` before a question, `title: none | text: ` before a
chunk. An image or a sound takes none. The model returns 768 values. These are
constants of the model, not settings.

Chunks are sent `RAG_EMBEDDING_BATCH_SIZE` per request. A 429 or a 503 is retried up
to five times while indexing.

Some servers cut a long text without saying so, and the end of the chunk is then never
found. Before its first document, the application embeds two texts of about
`RAG_CHUNK_SIZE` tokens that differ only at the end, and refuses to index when their
vectors are the same.

## Database

- Liquibase owns the tables; the application only checks them at start-up.
- The migration converts a table made for another model: the vector column becomes
  `vector(768)`, and the documents that held vectors of another width are **deleted**.
  Index their files again. Their source files stay under `RAG_STORAGE_PATH`, each in a
  folder named after the ID of its document: remove them yourself.
- All chunks share one table. `rag_chunks.media_type` says what a vector represents:
  `text`, `image`, `audio`, or `video`, which nothing indexes yet.
- `rag_domains` lists the domains. `rag_documents.domain` names the one of a document,
  and its chunks do not repeat it. The foreign key has no cascade: the database itself
  refuses to delete a domain that a document names.
- Every value has its own typed column. A chunk keeps the titles above it
  (`header_path`), its own title and level, and `parent_id`, the section it belongs to.
- Each document records the model that embedded it. A search is refused while a
  document records another one, because vectors of two models are not comparable. The
  error gives the IDs of the first ten in `details.document_ids`.
- Each document also records how it was cut. Documents indexed before these columns
  existed hold no value there, and are rebuilt by the next `POST /rag/reindex`.
- A rebuild or a deletion locks the document's row before it writes, never during the
  embedding calls. A rebuild gives up when the content was replaced in the meantime.

## Approve what the agent writes

The agent reads passages that other people may have written, and a passage can hold an
instruction. So `index_document` and `create_domain`, its two tools that write, do nothing
until the user approves the call. The chat of `/dev-ui` asks. A client of `/run` receives a
function call `adk_request_confirmation`, whose `originalFunctionCall` shows what would be
written, and answers it in the same session with the ID of that call:

```json
{
  "app_name": "root", "user_id": "me", "session_id": "first",
  "new_message": {"role": "user", "parts": [{"functionResponse": {
    "id": "<id of the adk_request_confirmation call>",
    "name": "adk_request_confirmation",
    "response": {"confirmed": true}
  }}]}
}
```

With `false`, or with any other message, nothing is written. Show the call to a person: a
client that always answers `true` removes the protection.

## Errors

Every error is `{error_code, message, details}`. The agent's tools return the same codes.
The errors of the router and of ADK are named after their status, such as `NOT_FOUND`. One
answer comes before all this: without the right `ADK_API_TOKEN`, ADK sends a 401 with
`{error}`.

| Status | `error_code` | Meaning |
| --- | --- | --- |
| 400 | `UNSUPPORTED_DOCUMENT`, `UNSAFE_FILENAME`, `EMPTY_DOCUMENT` | The file cannot be indexed |
| 400 | `INVALID_INPUT` | The title or the URI cannot be stored, or the upload was interrupted |
| 403 | `ADMIN_REQUIRED` | The `X-Admin-Token` header is missing or wrong, or the API was started without `ADMIN_API_TOKEN` |
| 403 | `HOST_NOT_ALLOWED` | The API runs without `ADK_API_TOKEN` and the request was sent to another name than `localhost`: see [`ALLOWED_HOSTS`](SETUP.md#docker-and-access-to-the-api) |
| 404 | `DOCUMENT_NOT_FOUND` | Unknown document ID |
| 404 | `DOMAIN_NOT_FOUND` | Nobody created this domain, or it was deleted during the upload |
| 409 | `DOCUMENT_NOT_INDEXED` | An earlier upload of this content did not finish: send `force=true` |
| 409 | `DUPLICATE_DOCUMENT` | The new content of a `PUT` is already another document, named in `details` when it is known |
| 409 | `DOCUMENT_CHANGED` | Another request changed the document meanwhile: send yours again if it still applies |
| 409 | `DUPLICATE_DOMAIN` | The domain to create exists already |
| 409 | `DOMAIN_NOT_EMPTY` | The domain to delete still has documents, counted in `details` |
| 409 | `SOURCE_MISSING`, `SOURCE_ALTERED` | The stored original is absent, or is not the file that was indexed: upload the right file again with `force=true` |
| 413 | `DOCUMENT_TOO_LARGE` | Above `RAG_MAX_UPLOAD_BYTES` (5 MiB) or `RAG_MAX_CHUNKS_PER_DOC` (2,000), or a heading, a table header or a code fence that is too long: see [Limits](#limits). If the message names the stored original, raise the limit again, or move an altered file out of the storage before the upload with `force=true` |
| 422 | `INVALID_INPUT` | A field is missing, wrong, such as a `domain` with a space, or, in a JSON body, unknown, such as `topk`: see `details.errors` |
| 500 | `SOURCE_UNREADABLE` | The stored original exists but cannot be read: check its permissions |
| 500 | `CONFIGURATION_ERROR` | The proxy refuses the key, the model name or the text, returns another vector size, or cuts long texts |
| 502 | `EMBEDDING_ERROR` | The proxy failed, or its answer is not one valid vector per text |
| 503 | `EMBEDDING_UNAVAILABLE` | The proxy is unreachable or overloaded |
| 503 | `EMBEDDING_SCHEMA_MISMATCH` | The tables hold vectors of another width or model |
| 504 | `EMBEDDING_TIMEOUT` | No answer from the proxy within 60 seconds |

Neither the errors nor the logs quote the embedded texts or the key. With `DEBUG=true`, the
SQL statements are logged without their values.

## Limits

- Markdown, images and voice notes only, and source files on the local disk only.
- Chunk sizes are counted with LlamaIndex's tokenizer, not Gemma's, and leave out the
  titles added to each chunk.
- A heading and those above it hold 2,000 characters at most, spaces included, because each
  chunk repeats them. The fences of a code block that must be cut hold 8,000, and so does
  the header of a table with its row of dashes: above about 4,000 characters of width,
  remove the spaces that align the columns.
- One line of code or one table row longer than a chunk is cut as ordinary text.
- The agent answers each message on its own and does not see the earlier ones: write
  complete questions.
- The database and the source files are not one transaction. A failed request restores
  both, but a crash in the middle can leave them different.
- After a replacement, an old source that cannot be deleted stays on the disk, unused; the
  logs name it.
