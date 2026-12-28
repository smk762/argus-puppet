# Architecture decision records

argus-puppet's own decisions, one per file, in the MADR format that the suite's
[ADR-0001](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0001-record-architecture-decisions.md) sets
out. Decisions that span the suite live in
[argus-cortex's `docs/adr/`](https://github.com/smk762/argus-cortex/tree/dev/docs/adr). SUITE.md's "ADRs"
section says when a change needs one. Puppet's records build on these suite-wide ones:

- [cortex ADR-0002](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0002-share-code-through-cortex-and-talk-over-http.md):
  share code through argus-cortex; talk across repos over HTTP.
- [cortex ADR-0003](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0003-paved-roads-for-dangerous-operations.md):
  one cortex helper per dangerous operation (`fs`, `net`, `auth`, `limits`).
- [cortex ADR-0004](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0004-share-the-gpu-through-one-lease-contract.md):
  share the GPU through one lease contract.
- [cortex ADR-0009](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0009-containers-read-a-root-owned-group-readable-suite-file.md):
  containers read the suite file from a root-owned, group-readable directory mount.

Start a new record from [`0000-template.md`](0000-template.md) with the next free number, and add it to this table. An
accepted ADR is never edited: a change of mind is a new ADR that supersedes it, and only the old one's `status` and
`superseded-by` change.

The records below were backfilled from merged PRs, the epic (#1), `docs/` and INVARIANTS.md (#19). They are
`proposed` until a maintainer accepts them.

| ADR | Title | Status | Date |
|---|---|---|---|
| [0001](0001-ship-only-permissive-pinned-estimator-weights.md) | Ship only permissive estimator weights, each pinned by SHA-256 | proposed | 2026-11-21 |
| [0002](0002-run-the-estimator-on-numpy-onnx-runtime-and-pillow.md) | Run the estimator on numpy, ONNX Runtime and Pillow alone | proposed | 2026-11-21 |
| [0003](0003-draw-control-images-in-the-openpose-convention-from-scratch.md) | Draw control images in the OpenPose convention, written from scratch | proposed | 2026-11-21 |
| [0004](0004-measure-sets-with-one-mirror-invariant-body-distance.md) | Measure sets with one mirror-invariant distance over the 17 body joints | proposed | 2026-11-21 |
| [0005](0005-judge-adherence-as-posed-and-one-to-one.md) | Judge pose adherence as posed, matching people one to one | proposed | 2026-11-28 |
| [0006](0006-derive-pose-labels-from-geometry-and-always-recompute.md) | Derive pose labels from geometry rules, and always recompute them | proposed | 2026-11-21 |
| [0007](0007-keep-frames-failing-the-age-check-out-of-a-library.md) | Keep a frame that fails the age check out of a pose library, and fail closed | proposed | 2026-11-21 |
| [0008](0008-bound-every-request-and-fence-the-data-root.md) | Bound every request: body cap and deadline, set and canvas caps, a fenced data root | proposed | 2026-11-21 |
| [0009](0009-report-the-real-device-and-refuse-explicit-cuda-without-a-gpu.md) | Report the device work really runs on; refuse explicit CUDA without a GPU | proposed | 2026-11-21 |
| [0010](0010-tell-a-broker-refusal-from-a-busy-gpu.md) | Tell a broker refusal apart from a busy GPU | proposed | 2026-11-21 |
| [0011](0011-build-sessions-from-the-hashed-bytes.md) | Build a model session from the bytes just hashed, and never trust a racy hash memo | proposed | 2026-11-21 |
| [0012](0012-grow-the-wire-contract-by-additive-minors.md) | Grow the wire contract by additive minors, checked in as a schema | proposed | 2026-11-21 |
| [0013](0013-keep-the-wire-models-in-argus-cortex.md) | Keep the wire models in argus-cortex, and re-export them from `models.py` | proposed | 2026-12-05 |
| [0014](0014-guard-the-host-and-trust-puppets-own-names.md) | Refuse an unlisted Host on every request, and trust puppet's own peer and service names | proposed | 2026-12-28 |

`0000-template.md` is the template, not a decision.
