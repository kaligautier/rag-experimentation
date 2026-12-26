# Run the ADK / Vertex evaluation

```bash
just eval-adk
```

The first run installs the `adk-eval` dependency group, which `adk eval` needs.

Evaluate RAG questions against the GR20 document already indexed locally:

```bash
just eval-adk rag_correctness_gr20
```

Prerequisites: the agent and its embeddings run on the local LiteLLM proxy, as for the
API. The judge runs on Vertex AI: `.env` must define `GOOGLE_CLOUD_PROJECT`, and
Application Default Credentials must be valid (`gcloud auth application-default
login`). `EVAL_MODEL` replaces the default judge, `gemini-3.1-pro-preview`.

For the GR20 dataset, PostgreSQL must be running, `RAG_DB_URL` must select the
initialized database, and the GR20 fixture must already be indexed. See the
[setup instructions](../../../docs/SETUP.md). Evaluation
calls the ADK tools directly; the HTTP API is only needed for the initial upload,
not for the evaluation itself.
