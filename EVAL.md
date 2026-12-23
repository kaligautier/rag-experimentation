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

## Google ADK provider

[`eval/provider.py`](eval/provider.py) runs the Google ADK agent directly and
returns its answer alongside the passages extracted from the agent's
`search_documents` trace. The context assertions grade passages retrieved during
that invocation, and the provider exports ADK traces to Promptfoo's local OTLP
collector. It adapts Promptfoo's [Google ADK provider example](https://github.com/promptfoo/promptfoo/blob/main/examples/integration-google-adk/provider.py)
to this project's retrieval evidence and evaluation suites.

Live runs call models and can incur costs; CI does not run them. The ADK
reference-answer evaluation is documented in its [overview](eval/rag/correctness/OVERVIEW.md).
