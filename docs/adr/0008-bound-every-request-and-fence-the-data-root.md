---
status: proposed
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [server, security]
---

# 0008. Bound every request: body cap and deadline, set and canvas caps, a fenced data root

## Context and problem

Puppet's HTTP service has no auth, so reaching the port is host access (CLAUDE.md "Judgment calls"). Its work is
expensive. A pose set's distance matrix is O(N^2), a render canvas allocates width × height, and an upload can be
streamed slowly or chunked past any declared length. One route, `POST /pose/scan`, writes sidecars under a path the
caller names (#3).

## Decision drivers

- Phase 0 required that there be no state-changing route without the read-only and origin guards, and no caller path
  outside a configured root (#1).
- The server review on #3 found twelve ways around the bounds, including chunked multipart past the cap, body reads
  with no deadline, and oversized sets validated before they were counted (#3, "Review passes").

## Considered options

1. **One read path for every body (`read_capped`, then `read_json`) that counts the cap as the body streams and
   enforces a deadline, with sets pre-counted on the raw bytes, plus a data-root fence.** Chosen (#3; commits
   546da6d, c185dd5, 8071ef6, 28a8441, e7f640f).
2. Other options are not recorded.

## Decision

In `src/argus_puppet/server/app.py`, every body goes through `read_capped`, which counts the cap whether or not a
length is declared. Its deadline is `ARGUS_PUPPET_BODY_TIMEOUT_S`: a stalled body gets a 408 and frees its admission
slot. JSON bodies go through `read_json`, set bodies are pre-counted by `set_precheck` before validation, and the
input is never echoed. Compute runs through `asyncio.to_thread` under bounded admission. `install_guards` orders
CORS, then read-only, then origin. `/pose/scan`, `/stats` and `/compare` paths are fenced under
`Settings.data_root` with cortex's `safe_join`, and an empty root refuses. The must-never tests walk every unsafe
route (INVARIANTS.md).

## Consequences

- Good: a new route gets the bounds by reading its body through these helpers. Any route that doesn't fails the
  walking tests.
- Bad: `request.body()`, `.form()` and FastAPI body parameters are off limits, which takes some FastAPI conveniences
  away (CLAUDE.md "Layout").
- Bad: sets past `max_set_results` are refused, not truncated.

## When to revisit

When puppet gains auth, or a route needs streaming output. Not otherwise recorded.

## Sources

- smk762/argus-puppet#1 (phase 0); smk762/argus-puppet#3 ("Review passes").
- Commits 546da6d, c185dd5, 8071ef6, 28a8441, e7f640f; INVARIANTS.md; CLAUDE.md.
- cortex ADR-0003 (`fs`, `limits`).
