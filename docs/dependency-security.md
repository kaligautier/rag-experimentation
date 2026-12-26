# Dependency audit

CI audits the installed locked dependencies, including development tools. Any
known finding fails the job, except the reviewed ones listed below.

To add an exception, record the reviewed advisory here (affected API, why the
application is not exposed, review date and reassessment deadline) and pass only
that advisory ID to `pip-audit --ignore-vuln` in `.github/workflows/ci.yml`.

| Exception | Package | Why the application is not exposed | Reviewed | Reassess by |
| --- | --- | --- | --- | --- |
| CVE-2026-137940 (GHSA-rr9w-vmjp-9cg9) | `pillow` 13.0.0, through `llama-index-core` | A crafted image crashes `ImageMath` divisions. Neither the application nor any installed Python package calls `ImageMath`, and the images it receives go to the embedding server without being opened. No fixed version exists yet. | 2026-12-22 | 2027-01-22, or the next `pillow` release |

The NLTK exception for CVE-2026-81726 was removed on 2026-11-19: NLTK 3.10.4
fixes it.

Indirect dependencies are kept at a patched version by
`[tool.uv] constraint-dependencies` in `pyproject.toml`, so that a later lock
cannot bring a vulnerable one back:

| Package | Minimum | Advisories fixed | Brought by |
| --- | --- | --- | --- |
| `httpcore2` | 2.10.0 | PYSEC-2026-3844 | LiteLLM, through `huggingface-hub` |
| `httpx2` | 2.12.0 | PYSEC-2026-3846, PYSEC-2026-3848, PYSEC-2026-3849 | LiteLLM, through `huggingface-hub` |

`litellm` is a direct dependency with a narrow range, `>=1.114.1,<1.115`. The
1.107.0 release was compromised, so a new minor version is reviewed before the
range moves: `uv lock --upgrade` alone must not bring it. The range is above the
one google-adk 2.17.1 declares for its optional LiteLLM extra
(`>=1.84,<1.106.3`), which this project does not install; the unit tests build the
ADK connector with the locked version.

The `adk-eval` group holds what `adk eval` imports, for `just eval-adk` only. The extra
`google-adk[eval]` is not used, because it also limits LiteLLM to older versions.
`just install` and the image leave the group out, so CI does not audit it.

`idna>=3.18` is listed with them: the patched `httpx2` requires it, and without
it the resolver keeps the locked `idna` and falls back to an older
`huggingface-hub` instead of upgrading `httpx2`.
