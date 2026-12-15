---
status: proposed
date: 2026-12-05
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [wire, versioning, cortex]
---

# 0013. Keep the wire models in argus-cortex, and re-export them from `models.py`

## Context and problem

The pose wire types were to move into argus-cortex "once a second package reads them" (#1, phase 3; ADR-0012). By
December 2026 five packages read them, and none shared a definition. curator and lens parse raw dicts. proof and
darkroom keep their own partial Pydantic copies. mint reads library files and sidecars with `.get()`. Each checks
`puppet_version` differently: curator uses `argus_cortex.wire.check_version`, proof and lens check the major by hand,
and darkroom and mint don't check it. darkroom and mint each hard-code the 133-keypoint layout.

## Decision drivers

- Code two or more repos need lives in cortex and is imported, not copied (argus-cortex ADR-0002; CLAUDE.md "What
  this is").
- Readers must not break: field names, class names and `puppet_version` 1.4 stay as they are (ADR-0012).
- cortex's core is Pydantic only, and `import argus_cortex` may not load numpy (argus-cortex CLAUDE.md, "Must never
  happen").

## Considered options

1. **Move the whole contract (every model in `WIRE_MODELS`, the layout constants and the `MetricParams` defaults)
   unchanged to `argus_cortex.pose_wire`. `models.py` re-exports it.** Chosen: one version number still covers every
   document, and the schema cortex commits is byte-identical to `schema/puppet-wire.schema.json`.
2. **Move only the documents readers parse (`PoseResult`, `PoseSetStats`, `PoseSetComparison`, `PoseLibrary`,
   `PoseAdherence`, `BarePose`).** Rejected: `Health`, `ScanSummary` and the requests would need a second version
   number in puppet, or a cortex version shared with types cortex doesn't hold.

## Decision

`argus_cortex.pose_wire` defines the models, `PUPPET_VERSION`, `PUPPET_MAJORS` and the layout constants
(`NUM_KEYPOINTS`, `POSE_LAYOUT`, `POSE_PARTS`, `NUM_CORE_JOINTS`, `MAX_PEOPLE`, `UNUSABLE_REASONS`, the
`DEFAULT_*` metric thresholds). `src/argus_puppet/models.py` re-exports them under their old names and keeps only
`SIDECAR_SUFFIX`, `sidecar_path` and `SCHEMA_PATH`. `skeleton.py` and `embedding.py` import the constants rather than
restating them, and `tests/test_models.py::test_the_skeleton_agrees_with_the_wire_layout` checks that the skeleton's
parts and core joints match the wire's. The array helpers (`keypoints_array`, `PersonPose.from_array`,
`BarePose.people`) import numpy only when they're called.

To change the contract, add the field in cortex with a `PUPPET_VERSION` minor and release cortex. Then bump puppet's
cortex pin, run `make schema`, and produce the field. `argus-puppet schema --check` still runs in CI, and now compares
the committed schema with the pinned cortex's models.

## Consequences

- Good: every reader can validate a reply with the producer's own models and get the major check for free.
- Bad: a new field ships in two releases (cortex, then puppet) instead of one.
- Gap: the readers still parse by hand until each one moves to `argus_cortex.pose_wire` on its next cortex bump (#1,
  phase 3).

## When to revisit

If the contract changes faster than cortex releases can follow, or if a second producer of pose documents appears.

## Sources

- smk762/argus-puppet#1 (phase 3); ADR-0012.
- argus-cortex ADR-0002; argus-cortex `src/argus_cortex/pose_wire.py`, `puppet-wire-schema.json`.
- The survey of readers at `origin/dev`, 2026-12-05: curator `bodypose.py`, proof `scoring/scorers/pose.py`, lens
  `reconcile/verifiers/pose.py`, darkroom `puppet.py`, mint `projects.py`.
