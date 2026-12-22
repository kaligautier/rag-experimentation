# Bruno collection: the RAG on a local setup

Exercises the API started by `just api` with the LiteLLM settings (agent and embeddings served by a LiteLLM proxy).

- Before the first run, follow the [local guide](../LOCAL_MODELS.md): the searches assume tables of 768 values.
- For `lab-8012`, start the API with `just api 8012`.
- In Bruno: *Open Collection*, pick this folder, then the `local` environment (port 8000) or `lab-8012`.
- From the command line, in this folder: `bru run 1-rag --env local`, then `bru run 2-agent --env local`.

| Folder | Content |
| --- | --- |
| `1-rag` | The RAG API alone: health, indexing of `docs/fixtures/gr20.md`, browsing, three searches (768, 256 and 128 dimensions). Calls the embedding model only. |
| `2-agent` | The ADK agent: opens a session, then asks a question it answers by searching the documents. Calls the chat model; expects `1-rag` to have indexed the document. |
| `3-cleanup` | Deletes the document whose ID is in `deleteDocumentId`. Run it separately: `bru run 3-cleanup --env local --env-var deleteDocumentId=<id>`, with an ID listed by `1-rag/03`. |

The questions are in English and the fixture is in French: the embedding model is multilingual.
No key is needed: the local API asks for none, and it is the API that talks to the LiteLLM proxy.
