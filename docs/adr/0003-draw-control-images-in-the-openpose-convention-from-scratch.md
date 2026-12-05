---
status: proposed
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [conditioning, render]
---

# 0003. Draw control images in the OpenPose convention, written from scratch

## Context and problem

Generation needs pose conditioning so it can be driven across poses (#1, "Why"). Pose ControlNets follow only a
figure drawn the way their training figures were drawn: the convention the OpenPose annotator introduced and the
DWPose / `controlnet_aux` annotators reproduce (`docs/conditioning.md` "The colour convention").

## Decision drivers

- Most SDXL pose ControlNets read the OpenPose colour convention (#1, phase 4).
- No OpenCV dependency ([ADR-0002](0002-run-the-estimator-on-numpy-onnx-runtime-and-pillow.md)), and no annotator
  code (`docs/conditioning.md`).
- A figure that differs from the annotator's is a different input to the model (`docs/conditioning.md`).

## Considered options

1. **Follow the convention as an interoperability spec, drawn from scratch in numpy and Pillow, and check it pixel
   by pixel against the reference annotator.** Chosen (#3, "Review passes"; `docs/conditioning.md`).
2. Other options are not recorded.

## Decision

`src/argus_puppet/render.py` draws the 18 OpenPose joints (the neck is the shoulders' midpoint), hands and face in
the convention's colours, with no feet. Limbs reproduce `cv2.ellipse2Poly` and `fillConvexPoly` in numpy
(`_ellipse_polygon`, `_fill_convex_polygon`), and geometry is truncated on the annotator's grid. Compared with
`controlnet_aux` at commit `b1aac318`, body and face are pixel-identical at the reference's own resolution (#3;
commits a7eee74, 6ce8d44). An image with nobody in it is refused (422) rather than answered with a black control
image (#15; INVARIANTS.md).

## Consequences

- Good: control images any OpenPose-convention ControlNet reads, without OpenCV or annotator code.
- Bad: hand lines differ by a few pixels, and resized canvases differ in 0.45 to 0.82 % of pixels, because the
  reference bilinear-resizes its drawing (#3; `docs/conditioning.md`).
- Bad: no ControlNet was run in the comparison (#3).

## When to revisit

When the pose ControlNets in use are trained on a different convention. Not otherwise recorded.

## Sources

- smk762/argus-puppet#1 ("Why", phase 4); smk762/argus-puppet#3 ("Review passes"); smk762/argus-puppet#15.
- `docs/conditioning.md` "The colour convention" and the pixel comparison section.
- Commits a7eee74, 6ce8d44.
