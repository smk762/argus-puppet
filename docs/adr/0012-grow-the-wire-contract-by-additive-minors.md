---
status: proposed
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [wire, versioning]
---

# 0012. Grow the wire contract by additive minors, checked in as a schema

## Context and problem

curator, lens, proof and darkroom read puppet's `PoseResult`, `PoseSetStats` and the other documents (#4, "Why";
`docs/index.md`). The contract had to grow within days of 1.0: labels (1.1, #4), unusable reasons (1.2, #5), health
device truth (1.3, #8) and adherence (1.4, #15). Every reader can't be updated at once.

## Decision drivers

- The epic asked for wire schema v1 "checked in and verified in CI" (#1, phase 0).
- A 1.x reader already ignores unknown fields, so a 1.0 reader accepts a 1.1 document (#4, "Compatibility").
- Shared wire-schema versioning lives in argus-cortex (CLAUDE.md "What this is").

## Considered options

1. **`puppet_version` on top-level payloads. A new field bumps the minor, and a rename or removal is a new major.
   `schema/puppet-wire.schema.json` is regenerated and checked in CI.** Chosen (#1; #4; `models.py`).
2. Other options are not recorded.

## Decision

Originally, only top-level payloads subclassed the versioned base in `src/argus_puppet/models.py`. As recorded in
ADR-0013, the authoritative wire models and `PUPPET_VERSION` now live in `argus_cortex.pose_wire`, and
`src/argus_puppet/models.py` re-exports them. Adding a field bumps the minor in `argus-cortex` first and is noted
in the version comment. Renaming or removing one is a new major. `argus-cortex` owns the upstream schema definition,
`make schema` regenerates this repo's checked-in copy at `schema/puppet-wire.schema.json`, and this repo's CI
workflow (`.github/workflows/ci.yml`) runs `argus-puppet schema --check` to fail on drift against the pinned
`argus-cortex` models. Older payloads still load: a 1.0 sidecar reads with `labels` null (#4).

## Consequences

- Good: readers that check only the major (curator requires major 1) keep working across minors.
- Bad: nothing can be renamed or removed without a major, which every reader has to take.
- Moved: the models now live in `argus_cortex.pose_wire`, so a new minor is a cortex release first (ADR-0013).

## When to revisit

Done in ADR-0013; revisit with it.

## Sources

- smk762/argus-puppet#1 (phases 0 and 3); smk762/argus-puppet#4; smk762/argus-puppet#5; smk762/argus-puppet#8;
  smk762/argus-puppet#15.
- `src/argus_puppet/models.py`; INVARIANTS.md (schema drift row).
- smk762/argus-curator ADR-0011 (curator requires `puppet_version` major 1).
