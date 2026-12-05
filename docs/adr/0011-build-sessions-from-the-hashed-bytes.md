---
status: proposed
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [models, integrity]
---

# 0011. Build a model session from the bytes just hashed, and never trust a racy hash memo

## Context and problem

Puppet checks each model file's SHA-256 ([ADR-0001](0001-ship-only-permissive-pinned-estimator-weights.md)). If the
session is then built by reopening the file by path, a file swapped between the check and the load runs unverified.
A memo of the hash keyed by file metadata saves rehashing for `/health`, but file timestamps tick coarsely. So two
same-size writes within one tick keep every part of the key, and the memo then vouches for the old bytes (#12).

## Decision drivers

- The server review on #3 found the load-after-check gap (#3, "Review passes": "models load from the bytes that were
  hashed").
- `test_check_model_verifies_size_and_hash` failed on a 6.12 kernel from a stale memo (#12).

## Considered options

1. **Load from the bytes `read_model` just read and hashed, with no memo on the load path. Memoise only for
   health and verify, and skip the memo for a file changed in the last 100 ms.** Chosen (commit 1bcc640; #12).
2. Other options are not recorded. #12 cites git's "racily clean" index handling as the precedent for the window.

## Decision

`runtime.load_session` builds the session from the bytes it hashed, never by reopening the file.
`runtime.check_model` memoises by path, device, inode, size, mtime and ctime, and doesn't memoise a file whose times
are within `_RACY_NS` (100 ms) of now. Tests: `tests/test_runtime.py::test_load_session_hashes_the_bytes_it_loads`,
`::test_the_hash_memo_is_invalidated_by_any_change_to_the_file`,
`::test_a_file_changed_within_one_clock_tick_is_not_memoised`.

## Consequences

- Good: a running session is always the verified file.
- Bad: every load reads and hashes the whole file (up to 134 MB, `docs/models.md`).

## When to revisit

Not recorded.

## Sources

- smk762/argus-puppet#3 ("Review passes"); smk762/argus-puppet#12.
- Commit 1bcc640; INVARIANTS.md.
