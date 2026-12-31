"""Mutually exclusive ONNX Runtime extras must be declared as uv conflicts.

``onnxruntime`` (``cpu`` and ``dev`` extras) and ``onnxruntime-gpu`` (``gpu`` extra) install into
the same ``onnxruntime`` import namespace and cannot coexist in one environment.
"""

from __future__ import annotations

import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _conflict_extra_pairs(conflicts: list[list[dict[str, str]]], *, package: str | None = None) -> set[frozenset[str]]:
    pairs: set[frozenset[str]] = set()
    for group in conflicts:
        extras = {
            entry["extra"]
            for entry in group
            if "extra" in entry and (package is None or entry.get("package") == package)
        }
        if len(extras) >= 2:
            for a in extras:
                for b in extras:
                    if a != b:
                        pairs.add(frozenset((a, b)))
    return pairs


def test_pyproject_declares_onnxruntime_extra_conflicts() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    conflicts = data.get("tool", {}).get("uv", {}).get("conflicts", [])
    pairs = _conflict_extra_pairs(conflicts)
    assert frozenset(("cpu", "gpu")) in pairs, "pyproject.toml must declare [tool.uv] conflict between cpu and gpu"
    assert frozenset(("dev", "gpu")) in pairs, "pyproject.toml must declare [tool.uv] conflict between dev and gpu"


def test_uv_lock_records_onnxruntime_extra_conflicts() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    package = next(pkg for pkg in lock["package"] if pkg["name"] == "argus-puppet")
    optional = package.get("optional-dependencies", {})

    cpu_extras = {extra for extra, deps in optional.items() if any(dep.get("name") == "onnxruntime" for dep in deps)}
    gpu_extras = {
        extra for extra, deps in optional.items() if any(dep.get("name") == "onnxruntime-gpu" for dep in deps)
    }
    assert cpu_extras and gpu_extras

    declared = _conflict_extra_pairs(lock.get("conflicts", []), package="argus-puppet")
    missing = [
        (cpu_extra, gpu_extra)
        for cpu_extra in sorted(cpu_extras)
        for gpu_extra in sorted(gpu_extras)
        if frozenset((cpu_extra, gpu_extra)) not in declared
    ]
    assert not missing, f"uv.lock is missing conflicts for overlapping onnxruntime extras: {missing}"


@pytest.mark.parametrize("extras", [("cpu", "gpu"), ("dev", "gpu")])
def test_uv_sync_rejects_conflicting_onnxruntime_extras(extras: tuple[str, str]) -> None:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not on PATH")
    args = [uv, "sync", "--dry-run", "--frozen", "--offline"]
    for extra in extras:
        args.extend(["--extra", extra])
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode != 0, f"expected uv sync to reject extras {extras}, got stdout={result.stdout!r}"
    assert "incompatible with the declared conflicts" in result.stderr
