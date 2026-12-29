"""Every variable puppet reads, declared once (cortex ADR-0010). ``.env.example`` is generated from :data:`SETTINGS`,
and CI fails when the two differ::

    python -m argus_cortex.settings --env-example argus_puppet.declared:SETTINGS

:mod:`argus_puppet.config` reads puppet's own values through these and checks them. Each comes from the process
environment, else the Argus suite file. ``ARGUS_CURATOR_URL`` and ``ARGUS_GPU_*`` are the suite's: every service on
the host shares them, and cortex reads them. Not here: ``ARGUS_BUILD`` and ``ARGUS_PEER``, which describe one container
and are read from its environment alone (:mod:`argus_cortex.service`), and what only ``compose.yaml`` reads
(``PUPPET_*``, docs/deploy.md).
"""

from __future__ import annotations

from argus_cortex.peers import peer_env, peer_token_env
from argus_cortex.settings import Setting, service_env

from argus_puppet import models, registry

DEFAULT_PORT = 8220
DEFAULT_MODEL_DIR = "~/.cache/argus_puppet/models"
DEFAULT_MAX_UPLOAD_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_PIXELS = 40_000_000
DEFAULT_MAX_PEOPLE = 20
DEFAULT_DET_THRESHOLD = 0.3
DEFAULT_NMS_IOU = 0.45
DEFAULT_MAX_SCAN_IMAGES = 2000
DEFAULT_POSE_CONCURRENCY = 2
# The distance matrix is O(N^2): 5000 is a 100 MB matrix.
DEFAULT_MAX_SET_RESULTS = 5000
# A one-person result is ~3.5 KB of JSON, so two sets of 5000 fit with room for crowds.
DEFAULT_MAX_JSON_BYTES = 128 * 1024 * 1024
# 60 s carries a full 50 MiB upload at about 1 MB/s.
DEFAULT_BODY_TIMEOUT_S = 60.0
# The age check asks this peer (POST /faces).
AGE_PEER = "curator"

_MODELS = "Models and device"
_SERVER = "Server"
_LIMITS = "Limits"
_AGE = "Age check (argus-puppet library build --age-check)"
_GPU = "GPU sharing (the suite's names: set them once in the suite file)"


def _own(name: str, help: str, **kw) -> Setting:  # noqa: A002, ANN003 - Setting's own field names
    return Setting(service_env("puppet", name), help, **kw)


# ── Models and device ────────────────────────────────────────────────
MODEL_DIR = _own(
    "MODEL_DIR",
    "Where the pinned model files live. The image sets /models.",
    default=DEFAULT_MODEL_DIR,
    section=_MODELS,
)
POSE_MODEL = _own(
    "POSE_MODEL",
    "The pose model, by registry name (`argus-puppet models list`).",
    default=registry.DEFAULT_POSE,
    section=_MODELS,
)
DETECTOR_MODEL = _own(
    "DETECTOR_MODEL",
    "The person detector, by registry name.",
    default=registry.DEFAULT_DETECTOR,
    section=_MODELS,
)
DEVICE = _own(
    "DEVICE",
    "auto, cpu or cuda. auto uses CUDA when it works, else the CPU. cuda refuses pose work (503) rather than run it\n"
    "on the CPU; compose.yaml's GPU service sets it.",
    default="auto",
    section=_MODELS,
)
GPU_MEM_LIMIT_MB = _own(
    "GPU_MEM_LIMIT_MB",
    "A cap on each ONNX Runtime CUDA session's arena, in MB, at least 256. Unset: 1024.",
    example="2048",
    section=_MODELS,
)

# ── Server ───────────────────────────────────────────────────────────
PORT = _own(
    "PORT",
    "Port, when `serve` gets no --port. The image passes --port 8220.",
    default=str(DEFAULT_PORT),
    section=_SERVER,
)
DATA_ROOT = _own(
    "DATA_ROOT",
    "The only root a caller-supplied path may fall under. Unset: routes given a path refuse it (409).",
    example="/data",
    section=_SERVER,
)
READ_ONLY = _own(
    "READ_ONLY",
    "1 refuses every state-changing request. A mistyped value stops puppet from starting.",
    example="1",
    section=_SERVER,
)
CORS_ORIGINS = _own(
    "CORS_ORIGINS",
    "Browser origins allowed to call the API, comma-separated. Unset: none.",
    example="https://studio.example",
    section=_SERVER,
)
TRUSTED_HOSTS = _own(
    "TRUSTED_HOSTS",
    "Host names (no port), comma-separated, that requests may reach puppet by, and a page may be served from and\n"
    "still write to its own server. An IP address and localhost need no entry; puppet and argus-puppet are exempt\n"
    "from the Host check only (the origin guard still needs a listed name).",
    example="puppet.example",
    section=_SERVER,
)

# ── Limits ───────────────────────────────────────────────────────────
MAX_UPLOAD_BYTES = _own(
    "MAX_UPLOAD_BYTES", "Largest accepted upload.", default=str(DEFAULT_MAX_UPLOAD_BYTES), section=_LIMITS
)
MAX_PIXELS = _own(
    "MAX_PIXELS",
    "Largest accepted image, or canvas to draw on, in pixels.",
    default=str(DEFAULT_MAX_PIXELS),
    section=_LIMITS,
)
MAX_PEOPLE = _own(
    "MAX_PEOPLE",
    f"People kept per image, highest detector score first (1 to {models.MAX_PEOPLE}). Bounds the pose batch, and the CUDA\n"
    "arena it grows.",
    default=str(DEFAULT_MAX_PEOPLE),
    section=_LIMITS,
)
DET_THRESHOLD = _own(
    "DET_THRESHOLD",
    "Person-detector score threshold, between 0 and 1.",
    default=str(DEFAULT_DET_THRESHOLD),
    section=_LIMITS,
)
NMS_IOU = _own(
    "NMS_IOU",
    "Detector non-maximum-suppression IoU, between 0 and 1.",
    default=str(DEFAULT_NMS_IOU),
    section=_LIMITS,
)
MAX_SCAN_IMAGES = _own(
    "MAX_SCAN_IMAGES",
    "Images one POST /pose/scan processes. The rest are skipped.",
    default=str(DEFAULT_MAX_SCAN_IMAGES),
    section=_LIMITS,
)
POSE_CONCURRENCY = _own(
    "POSE_CONCURRENCY",
    "Pose calls in flight at once, and separately the calls that compute on poses (1 to 64). Past it a call gets 503\n"
    "with Retry-After.",
    default=str(DEFAULT_POSE_CONCURRENCY),
    section=_LIMITS,
)
MAX_SET_RESULTS = _own(
    "MAX_SET_RESULTS",
    "Poses in one set of POST /stats or /compare; the distance matrix grows with the square.",
    default=str(DEFAULT_MAX_SET_RESULTS),
    section=_LIMITS,
)
MAX_JSON_BYTES = _own(
    "MAX_JSON_BYTES",
    "Largest JSON body POST /stats and /compare accept, which also bounds the people one body may carry (this / 2048).",
    default=str(DEFAULT_MAX_JSON_BYTES),
    section=_LIMITS,
)
BODY_TIMEOUT_S = _own(
    "BODY_TIMEOUT_S",
    "Seconds a request body may take to arrive. Past it: 408, and the call's admission slot is freed.",
    default=str(DEFAULT_BODY_TIMEOUT_S),
    section=_LIMITS,
)

# ── Age check ────────────────────────────────────────────────────────
AGE_URL = _own(
    "AGE_URL",
    "argus-curator's base URL for the age check, when it differs from ARGUS_CURATOR_URL. `off` ignores that too, which\n"
    "leaves the check unable to run and nothing sent.",
    example="http://localhost:8101",
    section=_AGE,
)
AGE_SOURCES = _own(
    "AGE_SOURCES",
    "Age estimators, comma-separated, whose answer the age check accepts, as curator names them in `source`.",
    default="mivolo",
    section=_AGE,
)
CURATOR_API_TOKEN = Setting(
    peer_token_env(AGE_PEER),
    "argus-curator's token, sent with each age check. Not sent over plain http:// unless the host is loopback or in\n"
    "ARGUS_PLAIN_HTTP_KEY_HOSTS.",
    secret=True,
    section=_AGE,
)
CURATOR_URL = Setting(
    peer_env(AGE_PEER),
    "argus-curator's base URL, shared by every service that calls it.",
    example="http://localhost:8101",
    section=_AGE,
)

# ── GPU sharing: cortex's names ──────────────────────────────────────
GPU_BROKER_URL = Setting(
    "ARGUS_GPU_BROKER_URL",
    "The GPU broker's URL. Setting it is enough to lease through the broker.",
    example="https://gpu-broker.example:8120",
    section=_GPU,
)
GPU_BROKER_TOKEN = Setting(
    "ARGUS_GPU_BROKER_TOKEN",
    "The broker's token. Not sent over plain http:// unless the host is loopback or in ARGUS_PLAIN_HTTP_KEY_HOSTS.",
    secret=True,
    section=_GPU,
)
PLAIN_HTTP_KEY_HOSTS = Setting(
    "ARGUS_PLAIN_HTTP_KEY_HOSTS",
    "Hosts, comma-separated, a token may be sent to over plain http://.",
    section=_GPU,
)
GPU_COORDINATOR = Setting(
    "ARGUS_GPU_COORDINATOR",
    "none, lease (a host-wide file lock plus a free-VRAM wait) or broker. Unset: broker when ARGUS_GPU_BROKER_URL is\n"
    "set, else none.",
    example="none",
    section=_GPU,
)
GPU_BROKER_FALLBACK = Setting(
    "ARGUS_GPU_BROKER_FALLBACK",
    "What to use while the broker cannot be reached: lease or none.",
    default="lease",
    section=_GPU,
)
GPU_TENANT_MANIFEST = Setting(
    "ARGUS_GPU_TENANT_MANIFEST",
    "The tenant manifest. The image sets /app/gpu-tenant.yaml. Unset: ./gpu-tenant.yaml, then that path.",
    example="/app/gpu-tenant.yaml",
    section=_GPU,
)
GPU_TENANT = Setting("ARGUS_GPU_TENANT", "Overrides the tenant name.", example="argus-puppet", section=_GPU)
GPU_LEASE_PATH = Setting(
    "ARGUS_GPU_LEASE_PATH",
    "The lease coordinator's lock file. Mount one host directory into every GPU service and name the same file in it.",
    example="/run/argus-gpu/argus-gpu.lock",
    section=_GPU,
)
GPU_LEASE_TIMEOUT_S = Setting("ARGUS_GPU_LEASE_TIMEOUT_S", "Seconds a lease waits.", example="300", section=_GPU)
GPU_LEASE_MAX_HOLD_S = Setting(
    "ARGUS_GPU_LEASE_MAX_HOLD_S",
    "Seconds the lease coordinator's lock may be held before a warning is logged. Unset: never.",
    example="900",
    section=_GPU,
)
GPU_DEVICE = Setting("ARGUS_GPU_DEVICE", "Which card NVML probes for free VRAM.", example="0", section=_GPU)

# Reviewed exemptions for the docs/deploy.md row check. Each suite name has no row of its own; the row of the
# setting beside it explains that name (ARGUS_PUPPET_AGE_URL explains ARGUS_CURATOR_URL, ARGUS_GPU_BROKER_URL explains
# ARGUS_PLAIN_HTTP_KEY_HOSTS). tests/test_declared.py subtracts exactly this list, so a comment and a second set cannot
# exempt different variables.
DOC_ROW_EXEMPT: tuple[tuple[Setting, Setting], ...] = (
    (CURATOR_URL, AGE_URL),
    (PLAIN_HTTP_KEY_HOSTS, GPU_BROKER_URL),
)

SETTINGS: tuple[Setting, ...] = tuple(value for value in list(vars().values()) if isinstance(value, Setting))
