# Evaluation corpus

The corpus indexed by `just eval-index` is `docs/fixtures/gr20.md` (the target
document) plus the three distractors in this folder. The distractors are long
trails described with the same headings and vocabulary as GR20 (dénivelé,
refuges, étapes) but different numbers, so a retriever that only matches topic
words returns the wrong trail.

| File | Trail | Role |
| --- | --- | --- |
| `../../../docs/fixtures/gr20.md` | GR20 | Target document |
| `tmb.md` | Tour du Mont-Blanc | Near distractor |
| `gr10.md` | GR10 | Near distractor |
| `gr5.md` | GR5 | Near distractor |

The distractors are evaluation fixtures with rounded figures, not travel
information. Changing a heading changes the gold labels:
`just test test/unit/evaluation/test_offline_datasets.py` then reports the
broken `expected_sections`. Bump `corpus_version` in the datasets whenever a
document changes.
