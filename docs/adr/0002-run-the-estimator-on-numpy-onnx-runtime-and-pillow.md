---
status: proposed
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [models, dependencies]
---

# 0002. Run the estimator on numpy, ONNX Runtime and Pillow alone

## Context and problem

The pinned models come with reference pipelines: mmpose for RTMPose, and rtmlib as a lighter runner. Those pipelines
handle the detector's letterbox and decoding, plus the pose model's crop and SimCC decoding. Taking one on as a
dependency brings its whole stack into the install and the container image (`docs/models.md` "Why no rtmlib, mmpose
or OpenCV").

## Decision drivers

- mmpose brings PyTorch and the OpenMMLab stack; rtmlib brings OpenCV (`docs/models.md`).
- The pipeline runs two ONNX files, and puppet needs a CPU path for small jobs and CI (#1, "Shape").
- The keypoints must match the reference, or the models' published accuracy stops applying (`docs/models.md`).

## Considered options

1. **Reimplement the pre- and post-processing in numpy over ONNX Runtime, with Pillow for decoding.** Chosen (#3,
   "Estimator"; `docs/models.md`).
2. **mmpose.** Rejected: PyTorch and the OpenMMLab stack (`docs/models.md`).
3. **rtmlib.** Rejected: it brings OpenCV (`docs/models.md`).
4. **Ultralytics.** Rejected on licence ([ADR-0001](0001-ship-only-permissive-pinned-estimator-weights.md)).

## Decision

`src/argus_puppet/estimator.py` implements the YOLOX letterbox, raw-head decoding and NMS, and RTMPose's box padding,
affine crop, normalisation and SimCC decoding, with the same resampling conventions. Given the same boxes, its
keypoints match rtmlib's to 0.000 px (`docs/models.md`). onnxruntime is an optional extra (`cpu` or `gpu`) and is
never imported at module level (`runtime.py`). OpenCV is never imported, including by the renderer
([ADR-0003](0003-draw-control-images-in-the-openpose-convention-from-scratch.md)).

## Consequences

- Good: a small install and image, and every step of the estimator lives in this repo (`docs/models.md`).
- Bad: puppet owns the parity with the reference pipeline. Bugs in it are puppet's to find, for example the bilinear
  taps gathered on uint8 (commit 73e94c4) and boxes under 2 px dropped after clipping (commit ffd3b1c).

## When to revisit

When a pinned model needs processing that can't reasonably be reproduced in numpy. Not otherwise recorded.

## Sources

- smk762/argus-puppet#1 ("Shape"); smk762/argus-puppet#3 ("Estimator").
- `docs/models.md` "Why no rtmlib, mmpose or OpenCV".
- Commits 73e94c4, ffd3b1c.
