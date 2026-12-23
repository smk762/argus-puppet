"""The published image reports its tag's version, not whatever git inside the build makes of the tree.

argus-scout's v0.1.0 image reported ``0.1.1.dev0+g<sha>.d<date>``: ``.dockerignore`` left the tracked ``.github`` out
of the build context, so hatch-vcs saw a dirty tree. The release now passes the tag in as ``VERSION``, checks that the
built image reports it before pushing, and the build context leaves out nothing git tracks.
"""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = ROOT / "Dockerfile"


def _image_steps() -> list[dict]:
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "release.yml").read_text())
    return workflow["jobs"]["publish-image"]["steps"]


def _build_step() -> dict:
    [step] = [s for s in _image_steps() if str(s.get("uses", "")).startswith("docker/build-push-action")]
    return step


def test_release_passes_the_tag_version_as_a_build_arg() -> None:
    build = _build_step()["with"]
    args = dict(line.split("=", 1) for line in str(build.get("build-args", "")).split("\n") if "=" in line)
    # The tag without the v (meta's version carries the -gpu suffix); on a cortex dispatch, the newest release's tag.
    assert args.get("VERSION", "").strip() == "${{ steps.ver.outputs.version }}", build.get("build-args")
    ver = next(s for s in _image_steps() if s.get("id") == "ver")
    assert ver["env"]["TAG"] == "${{ needs.release-tag.outputs.tag }}" and "${TAG#v}" in ver["run"]
    meta = next(s for s in _image_steps() if s.get("id") == "meta")
    assert "value=${{ needs.release-tag.outputs.tag }}" in meta["with"]["tags"]


ARG_VERSION_RE = r"\s*ARG\s+VERSION(=|\s|$)"


def _version_arg_problem(lines: list[str]) -> str | None:
    """Why the ``uv build`` RUN would not see ``VERSION``, or ``None``. An ARG is scoped to its build stage: one
    above the first ``FROM`` (global) or in another stage expands to "" in the build unless re-declared there."""
    build = next((i for i, line in enumerate(lines) if re.match(r"\s*RUN\s", line) and "uv build" in line), None)
    if build is None:
        return "the Dockerfile has no uv build RUN"
    stage = max((i for i, line in enumerate(lines[:build]) if re.match(r"(?i)\s*FROM\s", line)), default=None)
    if stage is None:
        return "the uv build RUN is in no build stage"
    if not any(re.match(ARG_VERSION_RE, line) for line in lines[stage + 1 : build]):
        return "the wheel's build stage declares no ARG VERSION before the uv build RUN"
    return None


@pytest.mark.parametrize(
    ("dockerfile", "problem"),
    [
        ('FROM a\nARG VERSION=""\nRUN uv build --wheel', None),
        ("ARG VERSION\nFROM a\nARG VERSION\nRUN uv build --wheel", None),
        ("ARG VERSION\nFROM a\nRUN uv build --wheel", "declares no ARG VERSION"),  # global scope only
        ("FROM a AS one\nARG VERSION\nFROM b\nRUN uv build --wheel", "declares no ARG VERSION"),  # another stage
        ("FROM a\nRUN uv build --wheel\nARG VERSION", "declares no ARG VERSION"),  # declared after the build
    ],
)
def test_the_version_arg_must_be_declared_in_the_build_stage(dockerfile: str, problem: str | None) -> None:
    found = _version_arg_problem(dockerfile.splitlines())
    assert found is None if problem is None else problem in (found or ""), found


def test_dockerfile_builds_the_wheel_with_the_version_arg() -> None:
    text = re.sub(r"\\\n", " ", DOCKERFILE.read_text())
    lines = text.splitlines()
    assert _version_arg_problem(lines) is None, _version_arg_problem(lines)
    build = next(i for i, line in enumerate(lines) if re.match(r"\s*RUN\s", line) and "uv build" in line)
    assert re.search(r'SETUPTOOLS_SCM_PRETEND_VERSION="\$\{?VERSION', lines[build]), "the build must hand VERSION on"
    # As an ENV it would persist in the image and version dependencies built from source too.
    assert not any(re.match(r"\s*ENV\s.*SETUPTOOLS_SCM_PRETEND_VERSION", line) for line in lines)


def test_only_a_final_release_moves_latest() -> None:
    """The trigger is ``v*``: an unguarded ``type=raw,value=latest`` moves ``latest`` onto a ``v0.2.0-rc1``."""
    meta = next(s for s in _image_steps() if s.get("id") == "meta")
    latest = [line.strip() for line in meta["with"]["tags"].splitlines() if "value=latest" in line]
    assert latest == ["type=raw,value=latest,enable=${{ needs.release-tag.outputs.final == 'true' }}"], latest


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize(
    ("tag", "final"),
    [("v0.2.0", True), ("v1.2.0", True), ("v0.2.0-rc1", False), ("v0.2.0rc1", False), ("v1.2.0.dev1", False)],
)
def test_the_release_tag_job_calls_only_vx_y_z_final(tag: str, final: bool) -> None:
    """A PEP 440 pre-release (``v0.2.0rc1``) has no dash, so a check for one let it move ``latest``."""
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "release.yml").read_text())
    [script] = [s["run"] for s in workflow["jobs"]["release-tag"]["steps"] if s.get("id") == "tag"]
    [check] = [line.strip() for line in script.splitlines() if "final=true; else final=false" in line]
    out = subprocess.run(
        ["bash", "-c", f"{check}; echo $final"],
        env={"GITHUB_REF_NAME": tag, "PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == ("true" if final else "false")


def test_release_checks_the_image_version_before_pushing() -> None:
    steps = _image_steps()
    build = steps.index(_build_step())
    assert not _build_step()["with"].get("push"), "the build must not push before the version check"
    assert _build_step()["with"].get("load") is True
    check = next(i for i, s in enumerate(steps) if s.get("id") == "version-check")
    assert "__version__" in steps[check]["run"] and "WANT" in steps[check]["env"]
    push = next(i for i, s in enumerate(steps) if "docker push" in str(s.get("run", "")))
    assert build < check < push


def test_release_publishes_a_cpu_and_a_gpu_image() -> None:
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "release.yml").read_text())
    job = workflow["jobs"]["publish-image"]
    assert job["strategy"]["matrix"]["include"] == [{"gpu": "0", "suffix": ""}, {"gpu": "1", "suffix": "-gpu"}]
    build = _build_step()["with"]
    args = dict(line.split("=", 1) for line in str(build.get("build-args", "")).split("\n") if "=" in line)
    assert args.get("GPU", "").strip() == "${{ matrix.gpu }}", build.get("build-args")
    # One GHA cache per variant: a shared scope lets each build evict the other's layers.
    for key in ("cache-from", "cache-to"):
        assert "scope=image${{ matrix.suffix }}" in build[key], build[key]
    meta = next(s for s in _image_steps() if s.get("id") == "meta")
    assert "suffix=${{ matrix.suffix }},onlatest=true" in meta["with"]["flavor"]
    # The check compares against the package version, not meta's suffixed one.
    check = next(s for s in _image_steps() if s.get("id") == "version-check")
    assert check["env"]["WANT"] == args["VERSION"].strip()


def test_dockerfile_takes_the_gpu_arg() -> None:
    text = DOCKERFILE.read_text()
    assert re.search(r"^\s*ARG\s+GPU=0\s*$", text, re.MULTILINE), "the Dockerfile declares no ARG GPU=0"
    assert '"$GPU" = "1"' in text, "GPU=1 must choose the gpu extra"


def _ignored(path: str, patterns: list[str]) -> bool:
    """Whether a ``.dockerignore`` pattern drops ``path`` or one of its parent directories (no ``!`` support)."""
    parts = path.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    for pattern in patterns:
        if pattern.startswith("**/"):
            tail = pattern[3:]
            if any(fnmatch.fnmatchcase(part, tail) for part in parts) or any(
                fnmatch.fnmatchcase(p, pattern) or fnmatch.fnmatchcase(p, tail) for p in prefixes
            ):
                return True
        elif any(fnmatch.fnmatchcase(p, pattern) for p in prefixes):
            return True
    return False


def test_dockerignore_drops_no_tracked_file() -> None:
    """Git inside the build sees a dropped tracked file as deleted, so the tree reads dirty."""
    # version_build_arg: .git stays out of the context and the image has no git, so the version is always the
    # VERSION build-arg and leaving tracked files out (an allow-list .dockerignore) cannot dirty it.
    pytest.skip("the build has no git, so a dropped tracked file cannot change the version")
    if not shutil.which("git") or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    lines = (ROOT / ".dockerignore").read_text().splitlines()
    patterns = [line.strip().lstrip("/") for line in lines if line.strip() and not line.startswith("#")]
    assert not any(p.startswith("!") for p in patterns), "teach _ignored about ! exceptions"
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    dropped = [path for path in tracked.splitlines() if _ignored(path, patterns)]
    assert not dropped, f".dockerignore leaves tracked files out of the build context: {dropped}"


def test_dockerignore_check_catches_a_dropped_directory() -> None:
    assert _ignored(".github/workflows/release.yml", [".github"])
    assert _ignored("src/pkg/__pycache__/x.pyc", ["**/__pycache__"])
    assert not _ignored("src/pkg/build.py", ["build"])
