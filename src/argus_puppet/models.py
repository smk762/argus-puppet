"""The wire contract: what a pose sidecar, the server and the CLI's ``--json`` carry.

The models live in :mod:`argus_cortex.pose_wire`, where argus-proof, argus-curator, argus-lens, argus-darkroom and
argus-mint read them too (docs/adr/0013). This module re-exports them for puppet's own code and adds what only
puppet needs: where a sidecar goes, and where the committed schema sits. Top-level payloads carry ``puppet_version``;
nested types do not. The conventions (keypoints, boxes, image names, unknown fields) are in that module's docstring.

Changing the contract is a cortex release first: add the field there with a ``PUPPET_VERSION`` minor (renaming or
removing one is a new major), release cortex, bump the pin here, then ``make schema`` and commit
``schema/puppet-wire.schema.json`` (CI's ``argus-puppet schema --check`` compares it with the pinned cortex's models).
"""

from __future__ import annotations

from pathlib import Path

from argus_cortex.pose_wire import (
    DEFAULT_ADHERENCE_THRESHOLD,
    DEFAULT_CLUSTER_THRESHOLD,
    DEFAULT_DIVERSITY_SCALE,
    DEFAULT_MIN_CLOSE_JOINTS,
    DEFAULT_MIN_JOINT_SCORE,
    DEFAULT_MIN_SHARED_JOINTS,
    DEFAULT_MIN_SHARED_LIMB_JOINTS,
    DEFAULT_MIN_USABLE_JOINTS,
    MAX_PEOPLE,
    NUM_CORE_JOINTS,
    NUM_KEYPOINTS,
    POSE_LAYOUT,
    POSE_PARTS,
    PUPPET_VERSION,
    SKIP_MAX_IMAGES,
    UNUSABLE_REASONS,
    WIRE_MODELS,
    AdherenceMatch,
    AdherenceRequest,
    Arms,
    BarePose,
    BBox,
    CompareRequest,
    Count,
    Coverage,
    DistanceQuantiles,
    EstimatorProvenance,
    Facing,
    Fit,
    Health,
    ImageOutcome,
    Keypoint,
    Keypoints,
    Layout,
    MetricParams,
    ModelRef,
    PartScores,
    PersonPose,
    PoseAdherence,
    PoseCluster,
    PoseLabels,
    PoseLibrary,
    PoseLibraryEntry,
    PoseMatch,
    PoseResult,
    PoseSetComparison,
    PoseSetItem,
    PoseSetSource,
    PoseSetStats,
    RenderOptions,
    RenderRequest,
    ScanRequest,
    ScanStatus,
    ScanSummary,
    Sha256,
    Stance,
    StatsRequest,
    Unit,
    UnusableReason,
    UnusableReasons,
)
from argus_cortex.pose_wire import PUPPET_MAJORS as SUPPORTED_PUPPET_MAJORS
from argus_cortex.pose_wire import PUPPET_SCHEMA_TITLE as WIRE_TITLE
from argus_cortex.pose_wire import pose_schema as render_wire_schema

# The committed schema, relative to the repo root (``argus-puppet schema`` writes it, ``--check`` compares).
SCHEMA_PATH = Path("schema/puppet-wire.schema.json")

# A pose sidecar sits beside its image as ``<stem>.pose.json`` (``<stem>.json`` is another package's sidecar).
SIDECAR_SUFFIX = ".pose.json"

# Sidecars and pose libraries describe the people in the source photos: owner read/write, group read, nothing for others.
DERIVED_FILE_MODE = 0o640


def sidecar_path(image: Path) -> Path:
    """Where *image*'s pose sidecar goes: ``photo.jpg`` -> ``photo.pose.json`` in the same directory."""
    return image.with_name(image.stem + SIDECAR_SUFFIX)


__all__ = [
    "AdherenceMatch",
    "AdherenceRequest",
    "Arms",
    "BBox",
    "BarePose",
    "CompareRequest",
    "Count",
    "Coverage",
    "DEFAULT_ADHERENCE_THRESHOLD",
    "DEFAULT_CLUSTER_THRESHOLD",
    "DEFAULT_DIVERSITY_SCALE",
    "DEFAULT_MIN_CLOSE_JOINTS",
    "DEFAULT_MIN_JOINT_SCORE",
    "DEFAULT_MIN_SHARED_JOINTS",
    "DEFAULT_MIN_SHARED_LIMB_JOINTS",
    "DEFAULT_MIN_USABLE_JOINTS",
    "DERIVED_FILE_MODE",
    "DistanceQuantiles",
    "EstimatorProvenance",
    "Facing",
    "Fit",
    "Health",
    "ImageOutcome",
    "Keypoint",
    "Keypoints",
    "Layout",
    "MAX_PEOPLE",
    "MetricParams",
    "ModelRef",
    "NUM_CORE_JOINTS",
    "NUM_KEYPOINTS",
    "POSE_LAYOUT",
    "POSE_PARTS",
    "PUPPET_VERSION",
    "PartScores",
    "PersonPose",
    "PoseAdherence",
    "PoseCluster",
    "PoseLabels",
    "PoseLibrary",
    "PoseLibraryEntry",
    "PoseMatch",
    "PoseResult",
    "PoseSetComparison",
    "PoseSetItem",
    "PoseSetSource",
    "PoseSetStats",
    "RenderOptions",
    "RenderRequest",
    "SCHEMA_PATH",
    "SIDECAR_SUFFIX",
    "SKIP_MAX_IMAGES",
    "SUPPORTED_PUPPET_MAJORS",
    "ScanRequest",
    "ScanStatus",
    "ScanSummary",
    "Sha256",
    "Stance",
    "StatsRequest",
    "UNUSABLE_REASONS",
    "Unit",
    "UnusableReason",
    "UnusableReasons",
    "WIRE_MODELS",
    "WIRE_TITLE",
    "render_wire_schema",
    "sidecar_path",
]
