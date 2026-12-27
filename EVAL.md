# RAG evaluation with Promptfoo

[README](README.md) · [Contributing](CONTRIBUTING.md)

RAG evaluation checks both retrieved documents and the answer generated from
them. The [LangSmith RAG tutorial](https://docs.langchain.com/langsmith/evaluate-rag-tutorial)
describes the general workflow: create a dataset of questions and expected answers,
run the application, and evaluate answer and retrieval quality.

The [Promptfoo RAG guide](https://www.promptfoo.dev/docs/guides/evaluate-rag/)
applies this separation through metrics for the answer and the retrieved context.
This repository evaluates each layer in its own suite, under `eval/offline/`:

| Suite | What it evaluates | Main assertions |
| --- | --- | --- |
| Generation | One agent answer per case, judged on every dimension | `regex`, `factuality`, `context-recall`; groundedness, relevance, similarity, claim precision/recall and the CRAG score as diagnostics |
| Abstention | Absent answers, false premises, questions for another tool | `llm-rubric`, `not-regex` on invented counts, `trajectory:tool-used`, `not-trajectory:tool-used` |
| Retrieval | Whether the gold sections and the key fact are retrieved | hit@k, recall@k and fact@k for dense k=1..5, hierarchical, BM25, hybrid RRF and random |

These dimensions answer different questions: a relevant answer can still be
unsupported or incorrect, and context relevance is not retrieval recall. The
dataset holds 52 answerable and 19 abstention cases over GR20, three distractor
trails and one fictional trail; [`eval/README.md`](eval/README.md) gives the metrics, thresholds,
confidence intervals, judge caveats and commands.

## Agent provider

[`eval/provider.py`](eval/provider.py) asks the running API's agent each question
over HTTP (`POST /run`, one ADK session per case) and returns its answer alongside
the passages of the `search_documents` calls found in the returned events. The
context assertions grade the passages retrieved during that run; the tool calls are
replayed as spans for Promptfoo's trace and trajectory assertions. Each suite starts
this API on the evaluation database, and stops it at the end.

Live runs call models and can incur costs; CI does not run them. The ADK
reference-answer evaluation is documented in its [overview](eval/rag/correctness/OVERVIEW.md).
