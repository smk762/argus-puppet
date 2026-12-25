---
status: proposed
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [models, licensing]
---

# 0001. Ship only permissive estimator weights, each pinned by SHA-256

## Context and problem

Puppet runs a person detector and a whole-body pose model on images that other packages then train or generate
from. Many pose models carry licences the suite can't take on. The best-known ones, OpenPose's CMU weights and
Ultralytics YOLO-pose, are non-commercial or AGPL-3.0 (#1, "Shape"). A model file swapped or corrupted on disk would
also change every keypoint without anyone noticing.

## Decision drivers

- "Licences first. Only permissive estimator weights" (#1, "Shape"). (Note: open exception for review in this
  proposed ADR — the chosen 133-keypoint weights were trained on COCO-WholeBody, whose dataset terms say research
  and non-commercial use; see Consequences.)
- The suite reaches AGPL code only as an external image, never as an import (#1, citing argus-cull's `agpl-import`
  rule; `docs/models.md` "The licence position").
- "Every model is pinned by SHA256 in the result, as proof pins its scorers" (#1, "Shape").

## Considered options

1. **DWPose's RTMPose students (OpenMMLab, Apache-2.0) with Megvii's own YOLOX (Apache-2.0), pinned in
   `registry.py`.** Chosen (#1 named RTMPose/DWPose as the leading candidates; #3).
2. **OpenPose CMU weights.** Rejected: non-commercial licence (#1; `docs/models.md`).
3. **Ultralytics YOLO / YOLO-pose.** Rejected: AGPL-3.0 (#1; `docs/models.md`).
4. **The Human-Art-trained YOLOX detectors the RTMPose tooling offers.** Rejected: Human-Art's terms are
   non-commercial (`docs/models.md` "The detector").

## Decision

`src/argus_puppet/registry.py` is the only list of models. An entry needs a licence on the allow-list (Apache-2.0,
MIT, BSD) and a 64-hex SHA-256 for the file and for any archive it ships in.
`tests/test_must_never.py::test_every_model_is_permissive_and_pinned` enforces both declared weight-file licence
string and SHA-256 pins only (it does not verify training-data terms). Each entry also records those terms
(`data_terms`); `::test_every_model_records_training_data_terms_that_are_permissive_excepted_or_openly_undecided`
fails for a new model whose terms are neither permissive nor covered by a dated `data_exception`. The four current
models are listed there as undecided. `argus-puppet models fetch`
checks the archive hash, then the file hash and size (`weights.py`). Every `PoseResult` records the SHA-256 of both
models (`docs/index.md`).

## Consequences

- Good (weight files only): each weight file's declared licence is permissive (Apache-2.0, MIT or BSD), and a result
  says exactly which bytes produced it. This does not mean the models are cleanly licensed for commercial use end
  to end, because the check covers only the weight file's declared licence, not its training-data terms.
- Bad (open decision for deciders): the weights were trained on COCO-WholeBody, whose dataset terms say research and
  non-commercial use. The registry and `docs/models.md` record this caveat and draw no conclusion (#3, "Known gaps").
  Every 133-keypoint model the project found shares it (`docs/models.md`). Because this ADR is `proposed`, a
  decider must either accept this as an explicit exception or revise the chosen option before setting `accepted`.
- Bad: adding a model means finding its licence and hashing it first.

## When to revisit

When a permissively licensed whole-body model trained on data with permissive terms appears. Not otherwise
recorded.

## Sources

- smk762/argus-puppet#1 ("Shape", phase 0).
- smk762/argus-puppet#3 ("Estimator", "Known gaps").
- `docs/models.md` "The licence position"; `src/argus_puppet/registry.py`; INVARIANTS.md.
