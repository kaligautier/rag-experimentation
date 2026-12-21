# Dependency audit

CI audits the installed locked dependencies, including development tools. Any
known finding fails the job; no advisory is currently excluded.

To add an exception, record the reviewed advisory here (affected API, why the
application is not exposed, review date and reassessment deadline) and pass only
that advisory ID to `pip-audit --ignore-vuln` in `.github/workflows/ci.yml`.

The NLTK exception for CVE-2026-81726 was removed on 2026-11-19: NLTK 3.10.4
fixes it.

Indirect dependencies are kept at a patched version by
`[tool.uv] constraint-dependencies` in `pyproject.toml`, so that a later lock
cannot bring a vulnerable one back:

| Package | Minimum | Advisories fixed | Brought by |
| --- | --- | --- | --- |
| `httpcore2` | 2.10.0 | PYSEC-2026-3844 | LiteLLM, through `huggingface-hub` |
| `httpx2` | 2.12.0 | PYSEC-2026-3846, PYSEC-2026-3848, PYSEC-2026-3849 | LiteLLM, through `huggingface-hub` |

`idna>=3.18` is listed with them: the patched `httpx2` requires it, and without
it the resolver keeps the locked `idna` and falls back to an older
`huggingface-hub` instead of upgrading `httpx2`.
