"""Read a folder's pose sidecars (``<stem>.pose.json``) back into :class:`~argus_puppet.models.PoseResult` s.

So a caller can write ``pose_set_stats(load_sidecars(folder))`` without re-running the estimator.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

from pydantic import ValidationError

from argus_puppet.models import SIDECAR_SUFFIX, PoseResult


class SidecarError(ValueError):
    """A sidecar that cannot be read or does not validate."""


def find_sidecars(folder: Path, *, recursive: bool = True) -> list[Path]:
    """Every ``*.pose.json`` under *folder* (or directly in it), sorted by path. Hidden names and symlinks (files and
    directories) are skipped."""
    root = Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a directory")
    if not recursive:
        return sorted(
            p
            for p in root.iterdir()
            if p.name.endswith(SIDECAR_SUFFIX) and not p.name.startswith(".") and p.is_file() and not p.is_symlink()
        )
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        base = Path(dirpath)
        for name in filenames:
            if name.startswith(".") or not name.endswith(SIDECAR_SUFFIX):
                continue
            p = base / name
            if p.is_file() and not p.is_symlink():
                found.append(p)
    return sorted(found)


def load_sidecar(path: Path) -> PoseResult:
    """One sidecar, validated (including its ``puppet_version``)."""
    try:
        return PoseResult.model_validate_json(Path(path).read_bytes())
    except (OSError, ValidationError, ValueError) as exc:
        raise SidecarError(f"{path}: {exc}") from exc


def load_sidecars(folder: Path, *, recursive: bool = True, skip_invalid: bool = False) -> list[PoseResult]:
    """Every pose sidecar under *folder*, sorted by path. An unreadable or invalid sidecar raises
    :class:`SidecarError`, or is skipped when *skip_invalid* is set."""
    return [result for _, result in load_sidecars_with_paths(folder, recursive=recursive, skip_invalid=skip_invalid)]


def load_sidecars_with_paths(
    folder: Path, *, recursive: bool = True, skip_invalid: bool = False
) -> list[tuple[Path, PoseResult]]:
    """As :func:`load_sidecars`, each result paired with the sidecar file it came from."""
    out: list[tuple[Path, PoseResult]] = []
    for path in find_sidecars(folder, recursive=recursive):
        try:
            out.append((path, load_sidecar(path)))
        except SidecarError:
            if not skip_invalid:
                raise
    return out


def sidecar_stem(path: Path) -> str:
    """The stem of *path*, stripping ``.pose.json`` as one suffix when present."""
    return path.name[: -len(SIDECAR_SUFFIX)] if path.name.endswith(SIDECAR_SUFFIX) else path.stem


def image_for_sidecar(sidecar: Path) -> Path | None:
    """The image a sidecar sits beside (``photo.pose.json`` -> ``photo.jpg``, any supported suffix and case), or
    ``None`` when there is none. With several (``photo.jpg`` and ``photo.png``) the first in sorted order, the one
    ``argus-puppet pose`` posed."""
    from argus_puppet.extract import IMAGE_SUFFIXES  # noqa: PLC0415 - extract pulls in the estimator stack

    sidecar = Path(sidecar)
    stem = sidecar_stem(sidecar)
    found = sorted(
        p
        for p in sidecar.parent.glob(f"{glob.escape(stem)}.*")
        if p.stem == stem and p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()
    )
    return found[0] if found else None
