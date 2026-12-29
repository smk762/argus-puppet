"""Settings, read from the ``ARGUS_PUPPET_*`` variables declared in :mod:`argus_puppet.declared`, and checked.

:data:`DEFAULT_PORT` is the only code constant for the port, and it may change. ``age_url`` is the one peer URL
(argus-curator, through :func:`argus_cortex.peers.peer_url`): puppet's own variable wins, then the suite-wide one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from argus_cortex.peers import PeerRefused, peer_url
from argus_cortex.settings import Setting

from argus_puppet import declared, registry
from argus_puppet.declared import (
    DEFAULT_BODY_TIMEOUT_S,
    DEFAULT_DET_THRESHOLD,
    DEFAULT_MAX_JSON_BYTES,
    DEFAULT_MAX_PEOPLE,
    DEFAULT_MAX_PIXELS,
    DEFAULT_MAX_SCAN_IMAGES,
    DEFAULT_MAX_SET_RESULTS,
    DEFAULT_MAX_UPLOAD_BYTES,
    DEFAULT_MODEL_DIR,
    DEFAULT_NMS_IOU,
    DEFAULT_PORT,
    DEFAULT_POSE_CONCURRENCY,
)
from argus_puppet.models import MAX_PEOPLE

DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")
Device = Literal["auto", "cpu", "cuda"]


class ConfigError(ValueError):
    """A setting that cannot be used."""


def _age_url() -> str:
    """argus-curator's base URL for the age check: ``ARGUS_PUPPET_AGE_URL``, else the suite-wide
    ``ARGUS_CURATOR_URL`` (each from the environment, then the suite file), else unset. ``off`` leaves it unset
    whatever the suite file says. A value that is set but is not an absolute http(s) URL is a :class:`ConfigError`
    naming the variable (never the value), not "unset"."""
    try:
        return peer_url(declared.AGE_PEER, declared.AGE_URL.name) or ""
    except PeerRefused as exc:
        raise ConfigError(str(exc)) from None


def _text(setting: Setting) -> str:
    return setting.get() or ""


def _number[T](setting: Setting, cast: Callable[[str], T], kind: str) -> T:
    """Not ``argus_cortex.settings.get_int``: that falls back to the default on a typo, and puppet refuses to start."""
    raw = _text(setting)
    try:
        return cast(raw)
    except ValueError as exc:
        raise ConfigError(f"{setting.name} {raw!r} is not {kind}") from exc


def _int(setting: Setting) -> int:
    return _number(setting, int, "a whole number")


def _float(setting: Setting) -> float:
    return _number(setting, float, "a number")


def _list(setting: Setting) -> tuple[str, ...]:
    return tuple(v.strip() for v in _text(setting).split(",") if v.strip())


@dataclass(frozen=True)
class Settings:
    port: int = DEFAULT_PORT
    # Where the pinned model files live, under their registry file names.
    model_dir: Path = Path(DEFAULT_MODEL_DIR).expanduser()
    pose_model: str = registry.DEFAULT_POSE
    detector_model: str = registry.DEFAULT_DETECTOR
    device: Device = "auto"
    # A cap on each ONNX Runtime CUDA session's arena, in MB; None: runtime.DEFAULT_GPU_MEM_LIMIT_MB.
    gpu_mem_limit_mb: int | None = None
    # The only root a caller-supplied path may fall under. None: routes that take a path refuse.
    data_root: Path | None = None
    read_only: bool = False
    cors_origins: tuple[str, ...] = field(default_factory=tuple)
    # Host names (no port) requests may reach puppet by (HostGuard) and a page may be served from and still write
    # to its own server (cross_site_refuse). An IP address and localhost need no entry; OWN_HOSTS exempts puppet
    # and argus-puppet from HostGuard only.
    trusted_hosts: tuple[str, ...] = field(default_factory=tuple)
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
    max_pixels: int = DEFAULT_MAX_PIXELS
    max_people: int = DEFAULT_MAX_PEOPLE
    det_threshold: float = DEFAULT_DET_THRESHOLD
    nms_iou: float = DEFAULT_NMS_IOU
    max_scan_images: int = DEFAULT_MAX_SCAN_IMAGES
    pose_concurrency: int = DEFAULT_POSE_CONCURRENCY
    max_set_results: int = DEFAULT_MAX_SET_RESULTS
    max_json_bytes: int = DEFAULT_MAX_JSON_BYTES
    body_timeout_s: float = DEFAULT_BODY_TIMEOUT_S
    # argus-curator's base URL for the age fail-safe (POST /faces?body=true): ARGUS_PUPPET_AGE_URL, else the suite's
    # ARGUS_CURATOR_URL. Empty: the age check cannot run, and nothing is ever sent anywhere. Only ever this configured
    # URL, never one a caller supplies.
    age_url: str = ""
    # The estimators whose answer the age check accepts (curator's ``source``).
    age_sources: tuple[str, ...] = ("mivolo",)

    def __post_init__(self) -> None:
        if not 1 <= self.port <= 65535:
            raise ConfigError(f"ARGUS_PUPPET_PORT {self.port}: must be between 1 and 65535")
        for setting, name, role in (
            ("POSE_MODEL", self.pose_model, "pose"),
            ("DETECTOR_MODEL", self.detector_model, "detector"),
        ):
            try:
                registry.get(name, role)  # type: ignore[arg-type]
            except KeyError as exc:
                raise ConfigError(f"ARGUS_PUPPET_{setting}: {exc.args[0]}") from exc
        if self.device not in DEVICES:
            raise ConfigError(f"ARGUS_PUPPET_DEVICE {self.device!r}: choose from {', '.join(DEVICES)}")
        if self.gpu_mem_limit_mb is not None and self.gpu_mem_limit_mb < 256:
            raise ConfigError(f"ARGUS_PUPPET_GPU_MEM_LIMIT_MB {self.gpu_mem_limit_mb}: must be at least 256")
        if self.max_upload_bytes < 1024:
            raise ConfigError(f"ARGUS_PUPPET_MAX_UPLOAD_BYTES {self.max_upload_bytes}: must be at least 1024")
        if self.max_pixels < 64 * 64:
            raise ConfigError(f"ARGUS_PUPPET_MAX_PIXELS {self.max_pixels}: must be at least {64 * 64}")
        if not 1 <= self.max_people <= MAX_PEOPLE:
            raise ConfigError(f"ARGUS_PUPPET_MAX_PEOPLE {self.max_people}: must be between 1 and {MAX_PEOPLE}")
        for setting, value in (("DET_THRESHOLD", self.det_threshold), ("NMS_IOU", self.nms_iou)):
            if not 0.0 < value < 1.0:
                raise ConfigError(f"ARGUS_PUPPET_{setting} {value}: must be between 0 and 1 (exclusive)")
        if self.max_scan_images < 1:
            raise ConfigError(f"ARGUS_PUPPET_MAX_SCAN_IMAGES {self.max_scan_images}: must be at least 1")
        if not 1 <= self.pose_concurrency <= 64:
            raise ConfigError(f"ARGUS_PUPPET_POSE_CONCURRENCY {self.pose_concurrency}: must be between 1 and 64")
        if self.max_set_results < 1:
            raise ConfigError(f"ARGUS_PUPPET_MAX_SET_RESULTS {self.max_set_results}: must be at least 1")
        if self.max_json_bytes < 1024:
            raise ConfigError(f"ARGUS_PUPPET_MAX_JSON_BYTES {self.max_json_bytes}: must be at least 1024")
        if not 0.0 < self.body_timeout_s <= 3600.0:
            raise ConfigError(f"ARGUS_PUPPET_BODY_TIMEOUT_S {self.body_timeout_s}: must be above 0 and at most 3600")
        if not self.age_sources:
            raise ConfigError("ARGUS_PUPPET_AGE_SOURCES: must name at least one age estimator")
        if self.age_url:
            from urllib.parse import urlsplit  # noqa: PLC0415

            parts = urlsplit(self.age_url.strip())
            if parts.scheme not in ("http", "https") or not parts.hostname:
                raise ConfigError("ARGUS_PUPPET_AGE_URL must be an http(s) URL with a host")

    def model_path(self, name: str) -> Path:
        """Where pinned model *name*'s file lives (whether or not it is there yet)."""
        from argus_cortex.fs import safe_join  # noqa: PLC0415

        return safe_join(self.model_dir, registry.get(name).filename, label="model filename")

    @classmethod
    def from_env(cls) -> Settings:
        try:
            try:
                from argus_cortex.settings import env_flag  # noqa: PLC0415
            except ImportError:
                from argus_cortex.server import env_flag  # noqa: PLC0415 - needs the [server] extra's starlette
            read_only = env_flag(declared.READ_ONLY)
        except ImportError:
            raw_ro = _text(declared.READ_ONLY).lower()
            if raw_ro in ("1", "true", "yes", "on"):
                read_only = True
            elif raw_ro in ("0", "false", "no", "off", ""):
                read_only = False
            else:
                raise ConfigError(f"ARGUS_PUPPET_READ_ONLY {raw_ro!r}: use 1 (read-only) or 0") from None
        except ValueError:  # set to neither an on nor an off value: never start writable on a typo
            raw = _text(declared.READ_ONLY)
            raise ConfigError(f"ARGUS_PUPPET_READ_ONLY {raw!r}: use 1 (read-only) or 0") from None
        data_root = _text(declared.DATA_ROOT)
        return cls(
            port=_int(declared.PORT),
            model_dir=Path(_text(declared.MODEL_DIR)).expanduser(),
            pose_model=_text(declared.POSE_MODEL),
            detector_model=_text(declared.DETECTOR_MODEL),
            device=_text(declared.DEVICE).lower(),  # type: ignore[arg-type]
            gpu_mem_limit_mb=_int(declared.GPU_MEM_LIMIT_MB) if _text(declared.GPU_MEM_LIMIT_MB) else None,
            data_root=Path(data_root).expanduser().resolve() if data_root else None,
            read_only=read_only,
            cors_origins=tuple(o.rstrip("/") for o in _list(declared.CORS_ORIGINS)),
            trusted_hosts=tuple(h.lower() for h in _list(declared.TRUSTED_HOSTS)),
            max_upload_bytes=_int(declared.MAX_UPLOAD_BYTES),
            max_pixels=_int(declared.MAX_PIXELS),
            max_people=_int(declared.MAX_PEOPLE),
            det_threshold=_float(declared.DET_THRESHOLD),
            nms_iou=_float(declared.NMS_IOU),
            max_scan_images=_int(declared.MAX_SCAN_IMAGES),
            pose_concurrency=_int(declared.POSE_CONCURRENCY),
            max_set_results=_int(declared.MAX_SET_RESULTS),
            max_json_bytes=_int(declared.MAX_JSON_BYTES),
            body_timeout_s=_float(declared.BODY_TIMEOUT_S),
            age_url=_age_url(),
            age_sources=_list(declared.AGE_SOURCES),
        )
