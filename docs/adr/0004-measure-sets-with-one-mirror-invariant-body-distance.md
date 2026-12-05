---
status: proposed
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [metrics, embedding]
---

# 0004. Measure sets with one mirror-invariant distance over the 17 body joints

## Context and problem

Evaluation needs to tell whether a LoRA's outputs vary in pose or collapse onto one composition, and whether an
output copies a training frame (#1, "Why", citing smk762/argus-proof#122). Each of those needs a distance between two
poses. A photo and its horizontal flip show the same pose, and training sets are often flip-augmented.

## Decision drivers

- Phase 2 asked for a vector "centred on the hips, scaled by torso length, mirror-invariant (left/right swap), with
  low-confidence joints masked" (#1).
- Feet are the least reliable points on generated images, and 110 hand and face points would swamp 17 body joints
  (`docs/pose-vector.md` "Which joints").
- Callers need to know why a pose couldn't be measured, not guess from a mean score (#5, "Why").

## Considered options

1. **Body-17, hip-centred, robust torso scale, masked joints, distance = min(D(a, b), D(a, mirror(b))).** Chosen
   (#1; #3; `docs/pose-vector.md`).
2. **Including feet, hands and face.** Rejected for the reasons above (`docs/pose-vector.md`).

## Decision

`src/argus_puppet/embedding.py` is the one distance under every set metric: diversity, clustering, the 2D scatter,
`compare` and the library's dedupe (`docs/pose-vector.md`). A pair sharing no confident joint is incomparable (`inf`
or NaN, never 0), and an exact handedness tie takes the lexicographically smaller orientation (#10).
`embed_or_reason` / `torso_frame_or_reason` are the single source of `unusable_reason` (wire 1.2), so a pose's
verdict and its reason can't disagree (#5).

## Consequences

- Good: a flipped copy of a training frame counts as a copy, and a flip-augmented set doesn't read as twice as
  diverse.
- Bad: this distance can't judge whether a generator held a pose as posed. That needs a separate, oriented
  comparison ([ADR-0005](0005-judge-adherence-as-posed-and-one-to-one.md)).
- Bad: a crop without a confident hip and shoulder can't be measured (#5).
- Bad: the thresholds (diversity scale 0.3, cluster 0.25, close match 0.04) were calibrated only on synthetic stick
  figures (#3, "Known gaps").

## When to revisit

When the thresholds are calibrated on a real LoRA run (#3, "Known gaps").

## Sources

- smk762/argus-puppet#1 ("Why", phase 2); smk762/argus-puppet#3; smk762/argus-puppet#5; smk762/argus-puppet#10.
- smk762/argus-proof#122.
- `docs/pose-vector.md`.
