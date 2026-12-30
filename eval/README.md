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
├── provider.py                    # Agent provider: POST /run, returns the answer and the retrieved passages, forwards the trace
├── lifecycle.py                   # Closes the embeddings client and DB pool after indexing
├── proxies.py                     # Reaches a local API without the system proxy
├── sections.py                    # Stable section labels from Markdown headings
└── offline/
    ├── manifest.py                # Corpus files and corpus version
    ├── index_corpus.py            # Indexes the corpus into rag_eval (just eval-index)
    ├── check_corpus.py            # Checks, before a suite, that the API serves that corpus
    ├── corpus/                    # Distractors and the fictional trail (GR20 itself is docs/fixtures/gr20.md)
    ├── datasets/
    │   ├── golden.yaml            # 52 answerable cases
    │   └── unanswerable.yaml      # 19 abstention cases
    ├── calibration/labels.csv     # Human labels of judge verdicts, filled by hand
    ├── generation/promptfooconfig.yaml
    ├── abstention/promptfooconfig.yaml
    └── retrieval/
        ├── retrieve.py            # Retrieval-only provider: dense, bm25, hybrid or random
        ├── retrievers.py          # The four retrievers and reciprocal rank fusion
        ├── tests.py               # Builds the native assertions from golden.yaml
        └── promptfooconfig.yaml
```

`src/test/unit/evaluation/test_offline_datasets.py` checks the datasets without any
model call: unique ids, known categories, natural queries with no tool instruction,
answer patterns that match their reference, and `expected_sections` that exist in
the chunked corpus. A heading change that breaks a gold label fails in PR checks.
`test_api_traces.py` asks the real application one question, with a scripted model, and
checks that its spans are the ones the suites judge.

## Corpus

`just eval-index` recreates a dedicated `rag_eval` database, applies the Liquibase
migrations and indexes GR20, three near distractors (TMB, GR10, GR5) and one
fictional trail (Sentier des Crêtes d'Orvane): 64 leaf sections in all. The
distractors share GR20's headings and vocabulary with different numbers. The
fictional trail has invented places and figures, so the model cannot answer its 5
cases from memory: a correct answer there proves the corpus was used. With
top_k = 5 the retriever returns about 8 % of the corpus. Report the number of
sections and k next to every retrieval figure.

## Suites

### Generation: one answer, every dimension

The agent answers each `golden.yaml` query once; every assertion grades that same
answer. Crossing verdicts on one answer is the RAGChecker diagnostic: correct but
not grounded points to parametric memory, grounded but wrong to retrieval or noise,
neither to hallucination. The previous design ran the agent once per metric, so
the verdicts came from different answers.

The assertions look at the run from two sides, and the config groups them the same way:

- **Black box:** the text of the answer, as any client of the API reads it. These
  metrics would judge another RAG without a change.
- **White box:** what happened inside, from the spans that the API exports and from the
  passages that its search returned. They say why an answer is right or wrong.

| Box | Metric | Assertion | Blocking | Why |
| --- | --- | --- | --- | --- |
| Black | `exact_fact` | `regex` on `answer_pattern` | yes | Code check of the key fact, the most reliable |
| Black | `correctness` | `factuality` against `reference` | yes | Only category D (contradiction) fails; the score is 0 or 1, so no threshold |
| Black | `crag` | `llm-rubric` with four categories | no (weight 0) | CRAG score: a wrong answer costs more than an abstention |
| Black | `answer_relevance` | `answer-relevance` | no (weight 0) | Regenerated-question similarity; checks no fact, weakest human correlation |
| Black | `answer_similarity` | `similar` against `reference` | no (weight 0) | Embedding similarity (RAGAS answer similarity); cheap trend, no fact check |
| Black | `claim_precision` | `context-faithfulness` with the reference as context | no (weight 0) | Share of answer claims the reference supports |
| Black | `claim_recall` | `context-recall` with the answer as context | no (weight 0) | Share of reference claims the answer states |
| White | `harness` | `trace-span-count` on `invoke_workflow *`, `trace-error-spans` | yes | The API ran once, its spans arrived and none failed |
| White | `retrieval_decision` | `trajectory:tool-used` `search_documents`, 1 to 3 calls | yes | Queries name no tool, so this is the agent's decision |
| White | `context_recall` | `context-recall` against `reference` | yes, 1 | Share of reference claims present in the retrieved passages |
| White | `groundedness` | `context-faithfulness` | no (weight 0) | Blocking once its false-failure rate is measured |
| White | `context_relevance` | `context-relevance` | no (weight 0) | With top_k = 5, one useful chunk scores 0.2: a blocking 0.5 punished a larger k |
| White | `model_calls` | `trace-span-count` on `generate_content *`, 1 to 4 | no (weight 0) | One call per allowed search, and the answer |
| White | `search_latency` | `trace-span-duration` on `rag.search`, 5 s | no (weight 0) | Provisional limit: set it from the first baseline |

`claim_precision` and `claim_recall` are the RAGChecker claim metrics built from
native assertions: the same judges, pointed at the reference instead of the
passages through `contextTransform` (`context.vars.reference`, `output`).
`derivedMetrics` report each mean over the run (`metric / __count`) and
`claim_f1`, the F1 of the two means (not the mean of per-case F1).

`crag` applies the [CRAG](https://arxiv.org/html/2406.04744) scale: perfect +1,
acceptable +0.5, missing ("I don't know") 0, wrong −1. An agent that invents a
figure scores worse than one that admits the corpus does not hold it, which a pass
rate cannot show. The rubric returns 1, 0.75, 0.5 or 0, and `crag_score`
(`2 * crag / __count - 1`) brings the mean back to −1..1: above 0, the agent is
right more often than wrong. "Wrong" means contradicting the reference: the judge
sees only the reference, not the passages, so a correct detail the reference omits
is not counted wrong (`groundedness` and `claim_precision` measure additions).

Weight-0 assertions always pass and stay out of the pass rate, but keep their named
score in the results.

### Abstention

`unanswerable.yaml` holds adjacent questions whose answer is absent (10), false
premises (6) and questions for another tool (3). Two of the absent answers ask for
a number of stages, which no document gives: Gemma 4 answered "16 jours" for the
GR20, giving a duration as the answer without saying the count is missing. The
rubric's expected behaviour fails that answer explicitly, and a `not-regex`
(`invented_figure`) fails any "5 à 19 étapes" without a judge; a unit test checks
that no corpus sentence matches it. A binary `llm-rubric` interpolates
the query and the expected behaviour, because `llm-rubric` does not see the question
otherwise. Out-of-corpus and false-premise cases must search before answering;
should-not cases must call `calculate` or `get_current_time` and never
`search_documents`. The rubric and the patterns are the black box; the trajectory and
`harness`, as in the generation suite, are the white box. The provider runs with `require_search: false` here.

### Retrieval

`retrieve.py` runs one retriever and prints the ranked sections, one block per rank
(`#1`, the section label, then its text). `tests.py` turns each `golden.yaml` case
into three native assertions over that output:

| Metric | Assertion | Blocking | Formula over the top k |
| --- | --- | --- | --- |
| `hit_at_k` | `contains-any` on `expected_sections` | yes | 1 if at least one gold section is retrieved |
| `recall_at_k` | `assert-set` of one `contains` per gold label, `threshold: 0` | no (weight 0) | retrieved gold sections / gold sections |
| `fact_at_k` | `regex` on `answer_pattern` | no (weight 0) | 1 if the key fact appears in the retrieved text |

The column pass rate is hit@k. `derivedMetrics` give `hit_rate`,
`mean_recall_at_k` (macro: each case counts once) and `fact_rate`. The `assert-set`
matters: weight-0 `contains` outside a set are summed per label across the run,
which gives micro recall and a mean above 1. precision@k is not reported: with one
or two gold sections per case it is recall divided by k.

| Provider | Retriever |
| --- | --- |
| `random-k5` | 5 leaf sections drawn at random, seeded by the query: the floor |
| `bm25-k5` | Okapi BM25 (k1 = 1.5, b = 0.75) over heading path + text, accents folded, French stopwords |
| `dense-k1` … `dense-k5` | `POST /rag/search`, text passages as the agent's tool, flat, `similarity_threshold` 0 |
| `dense-k5-hierarchical` | The same endpoint with parent promotion, the agent's default |
| `hybrid-rrf-k5` | Reciprocal rank fusion (k = 60) of dense and BM25 top 20 |

**MRR@5 from the curve.** The dense columns are flat and exact, so top 3 is the
start of top 5. With H(k) the hit rate of `dense-k<k>`:

```
MRR@5 = H(1) + (H(2) - H(1)) / 2 + (H(3) - H(2)) / 3 + (H(4) - H(3)) / 4 + (H(5) - H(4)) / 5
```

`derivedMetrics` work inside one column, so this sum is read off the five columns
by hand. nDCG is not computed: with binary relevance and one or two gold sections
it ranks configurations like MRR.

**Reading the columns.** Random gives the floor, BM25 tells whether the questions
can be answered by word overlap, and dense must clearly beat both to justify
embeddings. Hybrid shows whether fusion helps; hierarchical shows what parent
promotion costs or brings at the same k. If `dense-k5` does not clearly beat
`random-k5`, the corpus is too easy for the test to mean anything. A comparison
case passes hit@k with one side retrieved; recall@k and the generation suite's
`context-recall` check the rest.

Measured without a model on 52 cases (64 sections, k = 5):

| Provider | hit@5 | mean recall@5 | fact@5 | hit@5 on `lexical_gap` |
| --- | --- | --- | --- | --- |
| `random-k5` | 8 % | 0.04 | 12 % | |
| `bm25-k5` | 79 % | 0.68 | 75 % | 0 / 7 |

On the other strata BM25 still finds 93 %: those questions name the trail and its
terms. The `lexical_gap` stratum is the test of the embeddings: short questions,
like real ones (6.8 words on average against 15.7 for synthetic ones, Kucia &
Gawlik 2026), that share no word with their gold sections apart from the trail's
name. A unit test enforces that rule with the BM25 tokenizer. Read the dense
columns on this stratum first (`--filter-metadata category=lexical_gap`).

The dense and hybrid columns embed each query with the RAG's embedding model, so
the suite is not a PR check. Run only the model-free columns with
`just eval-retrieval --filter-providers 'random-k5|bm25-k5'`. Varying
`embedding_dimensions` would need another `rag_eval` schema migrated at that width.

### What depends on the implementation

The goal is to judge the RAG's behaviour, not its algorithm. What each part relies on:

| Part | Depends on | Survives a change of |
| --- | --- | --- |
| Black box and context assertions | `POST /run`: the answer and the `search_documents` calls in its events | Embeddings, chunking, ranking, index, internal code |
| Trace and trajectory assertions | The names of ADK's spans and of `rag.search` | The same, but not an ADK release that renames its spans: a unit test compares the names |
| `fact_at_k`, `exact_fact` | The retrieved or answered text only | Chunking, headings, retriever |
| Dense columns | The `POST /rag/search` contract (query, top_k) | Embedding model, distance, index, storage, internal code |
| `hit_at_k`, `recall_at_k` | Section labels built from Markdown headings | Retriever and embeddings, not a heading change |
| BM25, hybrid and random columns | The chunker, to cut the same sections | Embeddings, database |

So `fact_at_k` is the retrieval metric to keep if chunking changes; the label
metrics need the corpus headings to stay stable, and the unit tests fail when a
heading change breaks a gold label.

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

Strata (answerable): `simple` 10, `numeric_conditional` 9, `list` 8, `lexical_gap`
7, `paraphrase` 6, `fictional` 5, `comparison` 4, `multi_section` 2, `aggregation`
1. Abstention: `out_of_corpus` 10, `false_premise` 6, `should_not_retrieve` 3. Filter one with
`just eval-generation --filter-metadata category=list`.

Gold labels are heading paths, `[Document title > Section > Subsection]`, because
chunk UUIDs change at every reindex. They are bracketed so a title never matches as
the prefix of a longer one, and contain no commas or double quotes, because
Promptfoo renders a list var comma-joined and splits it back. A title with a slash gives
one part per side, `[Guide > CI > CD]` for "CI/CD": the stored path uses the slash as its
separator. The configs set
`disableVarExpansion`, and the recipe exports `PROMPTFOO_DISABLE_VAR_EXPANSION`,
so a list var never multiplies a case.

All 71 cases are synthetic (written by `claude-opus-5-5`, a non-Gemini model) and
unreviewed. Review them against the corpus, then add a hand-written core from real
questions: synthetic sets rank retrievers reasonably but can reorder generators.

Review each case with these questions, then set `reviewed: true` and
`provenance: human` or keep `synthetic`:

1. Does the corpus answer it, and does `reference` say exactly that, no more?
2. Would two people grading an answer independently give the same verdict? If not,
   rewrite or drop the case.
3. Is it a real question, with no tool instruction and no yes/no answer to guess?
4. Does `answer_pattern` accept every correct wording ("6-7 h", "6 à 7 heures")?
5. Are all the sections that hold the answer in `expected_sections`?

Questions that the agent got wrong on real use (like the GR20 stages) are the best
additions: write them down with the answer the corpus supports.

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
different datasets. The 52 answerable cases detect a collapse or a gain of 15 to 20
points, not a 5-point refinement.

Model answers vary between runs. `just eval-generation --repeat 3` runs each case
three times; a case is reliable only when it passes all three (pass^3), which is
stricter than the mean pass rate. Once a baseline exists,
`PROMPTFOO_PASS_RATE_THRESHOLD` sets the pass rate below which a suite fails.

## Mapping to the LangSmith evaluators

The [LangSmith RAG tutorial](https://docs.langchain.com/langsmith/evaluate-rag-tutorial)
uses four judges. Each has a native Promptfoo equivalent here:

| LangSmith | Compares | Here |
| --- | --- | --- |
| Correctness | answer vs reference | `factuality` (judge) and `regex` on the key fact (code) |
| Relevance | answer vs question | `answer-relevance` |
| Groundedness | answer vs retrieved documents | `context-faithfulness` (`groundedness`) |
| Retrieval relevance | documents vs question | `context-relevance`, plus hit@k and recall@k against gold sections |

LangSmith's retrieval relevance passes when any retrieved document is related to
the question. `context-relevance` scores the share of retrieved context that is
needed, so it is stricter and stays a diagnostic. Gold sections give a reference
measure that LangSmith's tutorial does not have.

## Judge

The RAG runs on Gemma 4 and EmbeddingGemma 2. The judge is a Gemini model, called
through Promptfoo's [LiteLLM provider](https://www.promptfoo.dev/docs/providers/litellm/)
and the same proxy as the application (`LITELLM_API_BASE`).
Judge and agent come from different model families, which removes the risk of a
judge preferring its own outputs; Gemma and Gemini are still both Google models,
so calibration stays necessary.

| Role | Promptfoo provider | Proxy alias (default) | Override |
| --- | --- | --- | --- |
| Text judge (`factuality`, `context-*`, `llm-rubric`) | `litellm:<alias>` | `gemini-judge` | `PROMPTFOO_GRADER_MODEL` |
| Embeddings for `answer-relevance` and `similar` | `litellm:embedding:<alias>` | `gemini-embedding` | `PROMPTFOO_EMBEDDING_MODEL` |

Declare both aliases on the proxy, next to the RAG's models, for example:

```yaml
model_list:
  - model_name: gemini-judge
    litellm_params:
      model: vertex_ai/gemini-3.8-flash
      vertex_project: <gcp project>
      vertex_location: global
  - model_name: gemini-embedding
    litellm_params:
      model: vertex_ai/gemini-embedding-001
      vertex_project: <gcp project>
      vertex_location: europe-west1
```

Promptfoo reads `LITELLM_API_BASE` from the environment or `.env`; the judge
temperature is 0. Changing the judge changes only the proxy alias, not the configs.

The judge and the RAG under test use separate keys:

| Caller | Key | Must reach |
| --- | --- | --- |
| RAG under test (agent, embeddings) | `LITELLM_API_KEY` | `gemma-4-12b`, `embeddinggemma-2` |
| Judge | `PROMPTFOO_GRADER_API_KEY` | the two judge aliases |

With a budget-capped team key for the judge, Gemini spend is counted and capped;
once the cap is reached the proxy refuses the judge and the judged assertions
error until the budget resets. Without `PROMPTFOO_GRADER_API_KEY`, the judge uses
`LITELLM_API_KEY`, which then needs access to all four aliases.

## Calibration (next step)

A judge is trusted only once it agrees with a person on cases it has not seen.

1. Run the suites with `--repeat 3`, then open `just eval-view`.
2. For each judged metric (`correctness`, `groundedness`, `abstention`, `crag`), read
   the answer before the judge's reason and write your own verdict in
   `eval/offline/calibration/labels.csv`, one line per verdict: `judge_pass` as
   shown, `human_pass` yours. Oversample the judge's failures.
3. Put each case in one `split`: `dev` (about 45 %) to adjust rubrics, `test`
   (about 45 %) touched once the judge is frozen, `fewshot` (10 to 20 %) for rubric
   examples. All the verdicts of one case go in the same split.
4. In the spreadsheet, on the `test` lines of one metric, with human failures as the
   positives:
   - TPR = judge failures among human failures; TNR = judge passes among human passes.
   - Cohen's kappa = (po − pe) / (1 − pe), with po the observed agreement and pe =
     p_judge_pass × p_human_pass + p_judge_fail × p_human_fail.
   Publish TPR, TNR and kappa, never the raw agreement alone: a judge that always
   passes agrees 95 % of the time when 5 % of answers fail, and detects nothing.
5. Make `groundedness` blocking once its false-failure rate (1 − TNR) is known, and
   set `PROMPTFOO_PASS_RATE_THRESHOLD` per suite from the baseline minus the interval.

At this scale, 60 to 100 labels per metric give an indicative estimate, not a
validation. The default `factuality` and `context-recall` prompts are in English
while the cases are French: this calibration is also where their behaviour on
French shows.

Still to do: human review of the 71 cases and the calibration above, a core of real
questions, and multi-turn evaluation (the agent runs in `single_turn` mode today).

## Running

Prerequisites: `just install`, Node >= 22.22.0, Docker for PostgreSQL, and the
application set up as in [docs/SETUP.md](../docs/SETUP.md): Gemma 4 and
EmbeddingGemma 2 behind the LiteLLM proxy. The proxy must also serve the two judge
aliases above. Export `LITELLM_API_KEY` (for the API) and `PROMPTFOO_GRADER_API_KEY`
(for the judge) in the shell.

The suites test the application through its HTTP endpoints, as a client would:
`POST /run` for the agent (one ADK session per case) and `POST /rag/search` for the
dense retrieval columns. A failed run reports its HTTP status and the error code the
ADK session recorded, such as `ContextWindowExceededError`.

Each suite starts its own API from the current checkout, on the `rag_eval` database,
and stops it when it ends, fails or is interrupted. So it always measures the code,
the prompt and the `.env` of the moment. The API listens on `127.0.0.1:8001`
(`RAG_EVAL_API_PORT` chooses another port); the suite refuses to start when the port
is taken. Its log is `eval/.promptfoo/api-<suite>.log`. ADK sessions stay in memory.

This API pins its models and its search settings, so a stale `.env` cannot change what is
measured:

| Setting | Value | Override |
| --- | --- | --- |
| `LITELLM_MODEL` | `openai/gemma-4-12b` | `RAG_EVAL_MODEL` |
| `RAG_EMBEDDING_MODEL` | `embeddinggemma-2` | `RAG_EVAL_EMBEDDING_MODEL`, also for `just eval-index` |
| `RAG_TOP_K` | `5` | `RAG_EVAL_TOP_K` |
| `RAG_SIMILARITY_THRESHOLD` | `0` | `RAG_EVAL_SIMILARITY_THRESHOLD` |

Chunking follows the application's settings (300 tokens, overlap 50); gold labels are
heading paths, so they do not depend on it.

Before any question, the suite checks that `GET /rag/documents` lists exactly the
files of `manifest.py` in their current version. Run `just eval-index` when it does
not. That command recreates only the local `rag_eval`: empty a database given with
`RAG_EVAL_DB_URL` yourself before indexing a new corpus version.

```sh
just eval-check        # Validate every config, no model call (PR-safe)
just test test/unit/evaluation   # Provider and dataset tests, no model call (PR-safe)
just eval-index        # Recreate rag_eval and index the corpus (EmbeddingGemma 2)
just eval-generation   # 52 agent runs, each judged on every dimension (billable)
just eval-abstention   # 19 agent runs (billable)
just eval-retrieval    # 52 queries x 9 retrievers; dense and hybrid call the embedding model
just eval-retrieval --filter-providers 'random-k5|bm25-k5'   # No model call (the API still starts)
just eval              # The three suites in sequence; keeps a nonzero status on failure
just eval-view         # Results and traces on port 15500
just eval-api          # Only to debug: the suites' API, for RAG_EVAL_API_URL
```

Extra arguments go to `promptfoo eval` unchanged (`--repeat 3`,
`--filter-metadata category=fictional`, `--filter-providers ...`).

To debug a suite, or to evaluate a server that already runs, set `RAG_EVAL_API_URL`:

```sh
just eval-api          # In another terminal: the same API, port 8001
RAG_EVAL_API_URL=http://127.0.0.1:8001 just eval-generation
```

The suite then starts nothing and evaluates that server as it is. Restart it after
any change of code, prompt or `.env`: it keeps what it loaded at start-up, and the
suite cannot see the difference. The corpus is still checked. The overrides of the table
above and `RAG_EVAL_DB_URL` act only when the API starts: give them to `just eval-api`,
because the suite refuses them here.

Suites run with `--no-cache`: the Python provider's cache key hashes only the
provider file, so an agent change would not invalidate it, and a cached answer emits
no span. Reports go to `eval/.promptfoo/results/<suite>.json`; results, traces and the
Promptfoo database stay local and are ignored by Git and Docker.

## Tracing

Promptfoo opens a trace per case and passes its W3C `traceparent` to the provider. The
provider opens a `rag_http_provider` span under it and sends the header with each
request. ADK reads the header, so everything the API does for the case joins its trace:

```
rag_http_provider                        # eval/provider.py
└── invoke_workflow <agent>              # ADK
    └── invoke_agent <agent>
        ├── generate_content <model>     # The model decides to search
        ├── execute_tool search_documents
        │   └── rag.search               # InterrogationService
        │       ├── embeddings <model>   # The question, embedded
        │       ├── rag.vector_search    # pgvector
        │       └── rag.merge_parents    # When the search is hierarchical
        └── generate_content <model>     # The model answers
```

In the retrieval suite, `rag.search` is directly under the case: no agent runs. No
assertion reads these traces, they only show where a slow search spends its time.

The API and the provider export over OTLP HTTP to Promptfoo's receiver, on port 4318.
`just eval-api`, which the suites use, sets what the API needs:

| Variable | Value | Why |
| --- | --- | --- |
| `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` | `http://127.0.0.1:4318/v1/traces` | ADK exports its spans only when it is set |
| `OTEL_SERVICE_NAME` | `rag-api` | Tells the API's spans from the provider's (`rag-eval`) |
| `OTEL_BSP_SCHEDULE_DELAY` | `100` (ms) | Promptfoo reads the trace just after the answer, and stops once two reads 250 ms apart see as many spans; the default is 5 s |
| `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` | `SPAN_ONLY` | Puts prompts, answers, tool arguments and results in the spans |

If `harness` fails with "Found 0 spans matching pattern", the API sent nothing: a server
given with `RAG_EVAL_API_URL` was not started by `just eval-api`, or `HTTP_PROXY` is set
without `127.0.0.1` in `NO_PROXY`.

These variables act on the evaluation only, and win over those of the shell: an API that
sends its traces to Phoenix ([Setup](../docs/SETUP.md#see-what-happened-for-a-question))
does not change where a suite sends its own. The spans of the application never hold the
question by default, and ADK writes no content without the last variable: leave it out
wherever the questions are not test data. The traces of an evaluation hold questions and
tool arguments; keep them local.
