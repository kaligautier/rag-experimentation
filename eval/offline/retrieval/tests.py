"""Build the retrieval suite's tests from datasets/golden.yaml.

Each answerable case becomes a test with native assertions written out per
section, so one dataset feeds every suite without list templating:

- ``hit_at_k`` (blocking): ``contains-any`` on the gold labels.
- ``recall_at_k`` (weight 0): an ``assert-set`` of one ``contains`` per gold
  label. The set scores the mean of its children, so each row counts once with
  the fraction of its gold sections retrieved (macro recall). ``threshold: 0``
  keeps the set passing; weight-0 children outside a set would instead be
  summed per label across the run.
- ``fact_at_k`` (weight 0): ``regex`` on ``answer_pattern`` over the retrieved
  passages, which does not depend on headings or chunk boundaries.
"""

from pathlib import Path

import yaml

GOLDEN = Path(__file__).resolve().parents[1] / "datasets" / "golden.yaml"


def build_tests(cases: list[dict]) -> list[dict]:
    tests = []
    for case in cases:
        variables = case["vars"]
        sections = list(variables["expected_sections"])
        tests.append(
            {
                "description": case["description"],
                "vars": {"query": variables["query"]},
                "metadata": {**case["metadata"], "expected_sections": sections},
                "assert": [
                    {"type": "contains-any", "metric": "hit_at_k", "value": sections},
                    {
                        "type": "assert-set",
                        "metric": "recall_at_k",
                        "threshold": 0,
                        "weight": 0,
                        "assert": [
                            {"type": "contains", "value": label} for label in sections
                        ],
                    },
                    {
                        "type": "regex",
                        "metric": "fact_at_k",
                        "value": variables["answer_pattern"],
                        "weight": 0,
                    },
                ],
            }
        )
    return tests


def generate_tests(config=None):
    return build_tests(yaml.safe_load(GOLDEN.read_text(encoding="utf-8")))
