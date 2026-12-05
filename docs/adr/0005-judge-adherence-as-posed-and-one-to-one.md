---
status: proposed
date: 2026-11-28
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [conditioning, adherence]
---

# 0005. Judge pose adherence as posed, matching people one to one

## Context and problem

Puppet drew control images, but nothing checked that the generator then held the pose (#15). The set metrics'
distance treats a pose and its mirror image as the same
([ADR-0004](0004-measure-sets-with-one-mirror-invariant-body-distance.md)). For a conditioned generation, a figure
with the other arm raised is a failure.

## Decision drivers

- "Left and right matter": a mirror image must not count as adhering (#15).
- With several people, one output figure must not satisfy two target people, and listing order must not change the
  verdict (#15).

## Considered options

1. **An oriented distance with the mirrored one reported beside it, and greedy closest-first one-to-one matching.**
   Chosen (#15).
2. Other options are not recorded.

## Decision

`src/argus_puppet/adherence.py` (`pose_adherence`, `POST /adherence`, `argus-puppet adherence`) compares on
`embedding.oriented_distances`. Each match carries `distance` (as posed) and `mirrored_distance`, plus
`mirrored: true` when only the mirror image is within the threshold. The verdict is `adheres` when every usable target
person is within the threshold and there is at least one. An unusable target person is listed with its reason and
counts neither way (#15). Tests: `tests/test_adherence.py::test_a_mirror_image_does_not_adhere_and_is_named`,
`::test_one_output_person_cannot_stand_in_for_two_target_people`.

## Consequences

- Good: a mirrored or doubled-up generation is named rather than passed.
- Bad: the default threshold of 0.25 is the cluster cut and isn't calibrated on real ControlNet output. On synthetic
  figures, 4 % of different-pose pairs fall under it. `docs/conditioning.md` suggests about 0.1 for a strict check
  (#15).
- Bad: it compares pose shape only: not placement or size in the frame, and not hands, face or feet (#15).

## When to revisit

When the threshold is calibrated on real ControlNet output (#15).

## Sources

- smk762/argus-puppet#15 ("Pose adherence").
- `docs/conditioning.md`; INVARIANTS.md.
