# Evaluation corpus

The corpus indexed by `just eval-index` is `docs/fixtures/gr20.md` (the target
document), three distractors and one fictional trail from this folder. The distractors are long
trails described with the same headings and vocabulary as GR20 (dénivelé,
refuges, étapes) but different numbers, so a retriever that only matches topic
words returns the wrong trail.

| File | Trail | Role |
| --- | --- | --- |
| `../../../docs/fixtures/gr20.md` | GR20 | Target document |
| `tmb.md` | Tour du Mont-Blanc | Near distractor |
| `gr10.md` | GR10 | Near distractor |
| `gr5.md` | GR5 | Near distractor |
| `orvane.md` | Sentier des Crêtes d'Orvane | Fictional trail: a correct answer must come from retrieval |

The distractors are evaluation fixtures with rounded figures, not travel
information. GR20 is well known to language models, so a correct GR20 answer does
not prove retrieval; the fictional trail, with invented places and figures, is the
counterfactual check that grounding comes from the corpus. Changing a heading changes the gold labels:
`just test test/unit/evaluation/test_offline_datasets.py` then reports the
broken `expected_sections`. Bump `corpus_version` in the datasets whenever a
document changes.
