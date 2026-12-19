# RAG evaluation

[README](../README.md) · [Evaluation overview](../EVAL.md)

A RAG system is not evaluated with one score. Each suite here measures one layer,
so a wrong answer can be traced to evidence never retrieved, evidence retrieved but
ignored, or an unsupported addition.

## Terms

| Term | Meaning in this repository |
| --- | --- |
| **Offline** | A frozen dataset with references, run before merging or releasing, whether or not it calls a model. Everything in `eval/offline/` is offline. |
| **Online** | Judges without references applied to real traces (dev-ui sessions, later production). Not implemented yet. |

The earlier `eval/online/` folder ran a fixed dataset with references: offline in
this sense. It is replaced by `eval/offline/`. `eval/rag/correctness/` is the
separate ADK `adk eval` path and is unchanged.

## Layout

```
eval/
├── provider.py                    # Agent provider: runs root_agent, returns the answer and the retrieved passages
├── sections.py                    # Stable section labels from Markdown headings
└── offline/
    ├── manifest.py                # Corpus files and corpus version
    ├── index_corpus.py            # Indexes the corpus into rag_eval (just eval-index)
    ├── corpus/                    # Distractor trails (GR20 itself is docs/fixtures/gr20.md)
    ├── datasets/
    │   ├── golden.yaml            # 40 answerable cases
    │   └── unanswerable.yaml      # 15 abstention cases
    ├── generation/promptfooconfig.yaml
    ├── abstention/promptfooconfig.yaml
    └── retrieval/
        ├── retrieve.py            # Retrieval-only provider (vector or random)
        └── promptfooconfig.yaml
```

`src/test/unit/evaluation/test_offline_datasets.py` checks the datasets without any
model call: unique ids, known categories, natural queries with no tool instruction,
answer patterns that match their reference, and `expected_sections` that exist in
the chunked corpus. A heading change that breaks a gold label fails in PR checks.

## Corpus

`just eval-index` recreates a dedicated `rag_eval` database, applies the Liquibase
migrations and indexes GR20 plus three near distractors (TMB, GR10, GR5): 56 leaf
sections in all. The distractors share GR20's headings and vocabulary with
different numbers. With top_k = 5 the retriever returns about 9 % of the corpus,
against a quarter of the GR20 document alone. Report the number of chunks and k
next to every retrieval figure.

## Suites

### Generation: one answer, every dimension

The agent answers each `golden.yaml` query once; every assertion grades that same
answer. Crossing verdicts on one answer is the RAGChecker diagnostic: correct but
not grounded points to parametric memory, grounded but wrong to retrieval or noise,
neither to hallucination. The previous design ran the agent once per metric, so
the verdicts came from different answers.

| Metric | Assertion | Blocking | Why |
| --- | --- | --- | --- |
| `harness` | `trace-span-count`, `trace-error-spans` | yes | One provider span and no failed span per case |
| `retrieval_decision` | `trajectory:tool-used` `search_documents`, 1 to 3 calls | yes | Queries name no tool, so this is the agent's decision |
| `exact_fact` | `regex` on `answer_pattern` | yes | Code check of the key fact, the most reliable |
| `correctness` | `factuality` against `reference` | yes | Only category D (contradiction) fails; the score is 0 or 1, so no threshold |
| `context_recall` | `context-recall` against `reference` | yes, 1 | Share of reference claims present in the retrieved passages |
| `groundedness` | `context-faithfulness` | no (weight 0) | Blocking once its false-failure rate is measured |
| `context_relevance` | `context-relevance` | no (weight 0) | With top_k = 5, one useful chunk scores 0.2: a blocking 0.5 punished a larger k |
| `answer_relevance` | `answer-relevance` | no (weight 0) | Regenerated-question similarity; checks no fact, weakest human correlation |

Weight-0 assertions always pass and stay out of the pass rate, but keep their named
score in the results.

### Abstention

`unanswerable.yaml` holds adjacent questions whose answer is absent (7), false
premises (5) and questions for another tool (3). A binary `llm-rubric` interpolates
the query and the expected behaviour, because `llm-rubric` does not see the question
otherwise. Out-of-corpus and false-premise cases must search before answering;
should-not cases must call `calculate` or `get_current_time` and never
`search_documents`. The provider runs with `require_search: false` here.

### Retrieval

`retrieve.py` calls the search service directly and returns the labels of the
sections each hit covers. `contains-any` on `expected_sections` is hit@k; the pass
rate per provider gives the curve:

| Provider | Configuration |
| --- | --- |
| `random-k5` | 5 random leaf sections, seeded by the query: the baseline |
| `vector-k1`, `vector-k3`, `vector-k5` | Leaf vector search |
| `vector-k5-hierarchical` | The agent's default, with parent promotion |

If `vector-k5` does not clearly beat `random-k5`, the corpus is too easy. A
comparison case passes hit@k with one side retrieved; the generation suite's
`context-recall` checks that the whole reference was retrieved. Fractional
recall@k, MRR and nDCG need custom scoring and are not computed.

This suite embeds every query with Vertex, so it is not a PR check. Varying
`embedding_dimensions` would need another `rag_eval` schema migrated at that width.

## Dataset

Each case is a Promptfoo test: `vars` for what assertions read, `metadata` for what
filters and reports read.

| Field | Where | Meaning |
| --- | --- | --- |
| `query` | vars | Natural question, sent to the agent, no tool instruction |
| `reference` | vars | Complete expected answer, never sent to the agent |
| `answer_pattern` | vars | JavaScript regex for the key fact |
| `expected_sections` | vars | Heading-path labels of the sections holding the answer |
| `expected_behavior` | vars | Abstention only: what a correct answer does |
| `category` | metadata | Stratum; report results per stratum |
| `provenance`, `generator`, `reviewed` | metadata | Synthetic cases stay `reviewed: false` until a person checks them |
| `corpus_version` | metadata | Corpus the case was written for |

Strata: `simple`, `numeric_conditional`, `list`, `paraphrase`, `multi_section`,
`comparison`, `aggregation`, `out_of_corpus`, `false_premise`,
`should_not_retrieve`. Filter one with
`just _promptfoo eval -c ... --filter-metadata category=list`.

Gold labels are heading paths, `[Document title > Section > Subsection]`, because
chunk UUIDs change at every reindex. They are bracketed so a title never matches as
the prefix of a longer one, and contain no commas or double quotes, because
Promptfoo renders a list var comma-joined and splits it back. The configs set
`disableVarExpansion`, and the recipe exports `PROMPTFOO_DISABLE_VAR_EXPANSION`,
so a list var never multiplies a case.

All 55 cases are synthetic (written by `claude-opus-5-5`, a non-Gemini model) and
unreviewed. Review them against the corpus, then add a hand-written core from real
questions: synthetic sets rank retrievers reasonably but can reorder generators.

## Reading results

Automatic metrics compare configurations on aggregates; they are not verdicts on a
single answer. With every case drawn from four documents, the effective sample is
smaller still. The 95 % interval on a pass rate near 0.8:

| Cases | 95 % interval | Smallest detectable gap, unpaired / paired |
| --- | --- | --- |
| 2 | ±55 pts | none |
| 20 | ±18 pts | ≈35 / ≈25 pts |
| 50 | ±11 pts | ≈22 / ≈16 pts |
| 100 | ±8 pts | ≈16 / ≈11 pts |
| 250 | ±5 pts | ≈10 / ≈7 pts |

Compare two versions case by case on the same pinned dataset, never aggregates of
different datasets. The 40 answerable cases detect a collapse or a gain of 15 to 20
points, not a 5-point refinement.

## Judge

The text judge is `PROMPTFOO_GRADER_MODEL` (default `gemini-3.8-flash`), pinned in
each config's `defaultTest.options.provider`. It is a Gemini model like the
`gemini-2.5-flash` agent: judges tend to prefer outputs of their own family, so
treat model-graded scores as provisional until calibrated. Switching to another
family only changes the `id` in the `text` provider entries. The
`answer-relevance` embedding model renders no verdict and can stay Gemini.

The `factuality` and `context-recall` default prompts are in English while the
corpus and cases are French; measure their behaviour during calibration.

## Calibration (next step)

1. Run the suites, then label outputs by hand, oversampling failures.
2. Per judge (correctness, groundedness, abstention), publish TPR, TNR and Cohen's
   kappa rather than raw agreement.
3. Freeze the judge only after measuring it on a separate test split.
4. Make `groundedness` blocking once its false-failure rate is known, and set
   `PROMPTFOO_PASS_RATE_THRESHOLD` per suite from the baseline minus the interval.

At this scale, 60 to 100 labels per judge give an indicative estimate, not a
validation.

Still to do: repeats (`--repeat 3`) with pass^3 per case, a counterfactual document
the model cannot know, claim precision and recall through `derivedMetrics`, and
multi-turn evaluation.

## Running

Prerequisites: `just install`, Node >= 22.22.0, a configured `.env`, Google ADC
(`gcloud auth application-default login`) and Docker for PostgreSQL.

```sh
just eval-check        # Validate every config, no model call (PR-safe)
just test test/unit/evaluation   # Provider and dataset tests, no model call (PR-safe)
just eval-index        # Recreate rag_eval and index the corpus (Vertex embeddings)
just eval-generation   # 40 agent runs, each judged on every dimension (billable)
just eval-abstention   # 15 agent runs (billable)
just eval-retrieval    # 40 queries x 4 vector providers + random baseline (billable)
just eval              # The three suites in sequence; keeps a nonzero status on failure
just eval-view         # Results and traces on port 15500
```

Suites run with `--no-cache`: the Python provider's cache key hashes only the
provider file, so an agent change would not invalidate it, and a cached answer emits
no span. Reports go to `eval/.promptfoo/results/<suite>.json`; results, traces and the
Promptfoo database stay local and are ignored by Git and Docker.

## Tracing

`provider.py` follows Promptfoo's [Google ADK guide](https://www.promptfoo.dev/docs/guides/evaluate-google-adk/):
it attaches the W3C `traceparent`, opens a `promptfoo_google_adk_provider` span and
exports native ADK spans over OTLP HTTP to Promptfoo's receiver on port 4318. An
in-memory exporter keeps the current invocation's spans so the context assertions
grade the passages the agent actually retrieved.

ADK 2.17 emits tool content under `gen_ai.tool.call.arguments` and
`gen_ai.tool.call.result` only when content capture includes spans. The provider
sets it per run through `RunConfig(telemetry=TelemetryConfig(capture_message_content=SPAN_ONLY))`,
so the evaluation no longer depends on `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`
in `.env`, and the API keeps its default of no content in spans. The legacy
`gcp.vertex.agent.*` attributes (`ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN=1`) are still
read. Traces contain questions, tool payloads and passages; keep them local.
