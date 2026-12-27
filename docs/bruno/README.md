# Bruno collection

Checks a running API: every request has assertions. Follow [Setup](../SETUP.md) first.

In Bruno, open this folder and pick the `local` environment (port 8000) or `lab-8012`
(`just api 8012`). From the command line, in this folder:

```bash
bru run 1-rag --env local
bru run 2-agent --env local
bru run 4-media --env local
bru run 5-domains --env local --env-var adminToken="$ADMIN_API_TOKEN"
```

| Folder | Content |
| --- | --- |
| `1-rag` | Health, indexing of `docs/fixtures/gr20.md`, browsing, three searches (768, 256 and 128 dimensions), a replacement by the same file, then a reindexing. Calls EmbeddingGemma 2 only |
| `2-agent` | Opens a session and asks the agent a question it must answer from the document indexed by `1-rag` |
| `3-cleanup` | Deletes one document: `bru run 3-cleanup --env local --env-var deleteDocumentId=<id>`, with an ID listed by `1-rag/03` |
| `4-media` | Indexes an image and a voice note, then searches each `media_type` alone and all of them together. The embedding server must read images and sounds: see [Setup](../SETUP.md#images-and-voice-notes) |
| `5-domains` | Creates the domain `gr20`, indexes `gr20.md` in it, searches it alone, then checks that a domain with documents cannot be deleted, that an unknown one is refused and that the keywords can change. Start the API with [`ADMIN_API_TOKEN`](../SETUP.md#the-admin-token) |

The questions are in English and the document in French: both models are multilingual.
