---
status: proposed
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [metrics, labels, wire]
---

# 0006. Derive pose labels from geometry rules, and always recompute them

## Context and problem

Curation wants body-pose balance (standing, jumping, crouching, seated, lying; arms; facing), not just head angle
(#1, "Why"). Wire 1.1 then put each person's labels into `POST /pose` results and sidecars, so callers don't need a
second `/stats` call (#4). Once labels are stored, a stale or older sidecar could change the set metrics.

## Decision drivers

- Coverage labels are "derived from keypoints, not a classifier" (#1, phase 2).
- A 1.0 sidecar, a 1.1 sidecar, and one whose labels went stale after a rule change must give identical stats,
  comparisons and libraries (#4).

## Considered options

1. **Rules over keypoint geometry with named threshold constants, recomputed wherever labels are used.** Chosen
   (#1; #4).
2. **A trained classifier.** Not chosen: the epic asks for keypoint-derived labels (#1). No further reason is
   recorded.

## Decision

`labels.pose_labels(kp)` in `src/argus_puppet/labels.py` is the one source of labels. Extraction always recomputes
them, even when an estimator hands some back (#4). `/stats`, `/compare` and `build_library` recompute from keypoints
with the request's `min_joint_score`, and never read a stored `PersonPose.labels`.
`tests/test_metrics.py::test_stored_person_labels_never_change_stats_compare_or_library` enforces this, including
with deliberately wrong stored labels (#4).

## Consequences

- Good: a rule change applies to old sidecars at the next measurement, without re-posing.
- Bad: skip-existing doesn't rewrite a 1.0 sidecar to add labels. Callers reading `PersonPose.labels` directly need
  `overwrite` (#4).
- Bad: rules misread some shots until each one is fixed by hand, for example a cropped frontal shot read as a profile
  (commit 5e8a4b2).

## When to revisit

Not recorded.

## Sources

- smk762/argus-puppet#1 (phase 2); smk762/argus-puppet#4.
- `docs/metrics.md` (labels); commit 5e8a4b2; INVARIANTS.md.
