# Security audit of 30 December 2026

[FINAL-REPORT.md](FINAL-REPORT.md) is the report of
[Cloudflare's security-audit skill](https://github.com/cloudflare/security-audit-skill), as
it was generated, for the commit `8f996f6`. Its line numbers are those of this commit. A
model wrote the findings and another pass of a model checked them: read the code before you
act on one.

This page says what became of them. The report found nothing critical or high.

## Fixed with this report

The 16 confirmed medium findings have six causes. Each fix has tests that fail without it.

| Cause | Findings | Fix |
| --- | --- | --- |
| Long titles, copied into every section below before the chunk limit was checked | F-c7a5b6c83c, F-e18bcd07df, F-6ff40e4fe1; low: X-7ae9586b99, X-c5b14ed729 | A heading and those above it hold 2,000 characters at most, and the sections that hold text are counted while they are read |
| Oversized tables, code and sections, cut in full before the chunk limit was checked | F-92cb14f23c, F-fb4d7e49e2 | The parts are estimated before the cut and counted during it, and what each one repeats holds 8,000 characters at most |
| No check of the `Host` header (DNS rebinding) | F-f3d5ec49fc, F-a9479f5fe0, X-ab1b9b45fe | Without `ADK_API_TOKEN`, the API only answers to `localhost` and [`ALLOWED_HOSTS`](../SETUP.md#docker-and-access-to-the-api) |
| The agent could write without the user | F-f85ade24a4, F-a6346d149a, F-d67c5fac97, X-fc9b178a85 | [The user approves](../RAG.md#approve-what-the-agent-writes) each call to `index_document` and `create_domain` |
| `calculate` accepted a text or a list | F-8fc8251a0a, F-11ee31cc15 | It computes with finite numbers only: a text such as `"10"` is read as one, any other value is refused |
| The guide asked for `ssl=require`, which does not verify the database server | F-2f315fd138, X-c3d262f953 | [The guide](../SETUP.md#3-prepare-the-database) asks for `verify-full`, and the API logs a warning at start-up when a remote server is not verified |

## Still open

F-500e7449e4, the medium finding that the second check of the report left unclear: a very
long word is cut letter by letter, on the only chunking thread. It is less serious than
reported, because the time grows with the length only. Measured on 5 MiB without a space, it
takes up to 14 seconds and 840 MiB, not hours.

The 23 other low findings:

| Subject | Findings |
| --- | --- |
| No limit on a size: JSON bodies, search query, stored files, decoded images, long answers | F-37006670f5, F-b0e2e975b5, F-7e42052ae0, F-1ea8e8ed54, F-86c1a3812b, F-526a825212, F-11193e7b9e, F-9113a9e24a, X-3e29a670b0 |
| No limit on simultaneous work: reindexing, uploads, database connections | F-e062d80240, F-41b3dcbefc, F-032a8f4684, F-99ca2a1646 |
| Raw values in the logs, one of them a password when `LITELLM_API_BASE` holds one | F-416a24bdbd, F-a210d375e9, F-64e3b94f50, F-d769aca3e3, F-e442649867, X-af5b8a2abf, X-057fd23b09 |
| Data shown too widely: errors of `/run_sse`, `list_domains`, passages of deleted documents in the sessions | F-364e2024a0, F-d8596fde7b, X-1827e3a291 |

Smaller parts also remain:

- `just migrate-external` does not check the `sslmode` of its URL.
- A file of empty headings is still read to its end, without filling the memory.
- The two primitives of the report: the agent's instruction does not say that passages are
  data (F-59bc19fb3c), and failed admin tokens are not limited (F-7a5919d44a).

Always [export a token](../SETUP.md#docker-and-access-to-the-api) before you open the API to
a network. Until the limits above exist, whoever holds it can still exhaust the memory.
