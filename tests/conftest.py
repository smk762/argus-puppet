"""Shared fakes: images drawn in code, an estimator that needs no model, a coordinator that records its leases."""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import sys
import types
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from argus_cortex.gpu import GpuLease
from hypothesis import settings as _hyp
from PIL import Image, ImageDraw

from argus_puppet import registry
from argus_puppet.config import Settings
from argus_puppet.models import EstimatorProvenance, PersonPose
from argus_puppet.skeleton import NUM_KEYPOINTS

# Property tests (hypothesis): CI runs a fixed set of examples, so a red run is the same run on a re-try and a
# green one doesn't hide a flake behind luck; a local run explores new ones. HYPOTHESIS_PROFILE=deep hunts
# (thousands of examples per test) when the pose maths or an input parser changes.
_hyp.register_profile("ci", derandomize=True, deadline=None, print_blob=True, database=None)
_hyp.register_profile("dev", deadline=None)
_hyp.register_profile("deep", deadline=None, max_examples=3000)
_hyp.load_profile(os.environ.get("HYPOTHESIS_PROFILE") or ("ci" if os.environ.get("CI") else "dev"))


@pytest.fixture(autouse=True)
def _fresh_cuda_state(monkeypatch) -> Iterator[None]:
    """What is known about CUDA is process-wide: every test starts from nothing, and the driver probe (ctypes into
    libcuda) is stubbed to "a GPU is there", so a test decides the rest with its fake onnxruntime and sessions."""
    from argus_puppet import runtime

    runtime.reset_cuda_state()
    monkeypatch.setattr(runtime, "_probe_cuda_driver", lambda: None)
    yield
    runtime.reset_cuda_state()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch) -> None:
    """No test sees the developer's settings: not the shell's ``ARGUS_*`` variables that puppet or cortex read, and
    never the suite file (``ARGUS_ENV_FILE=off``), whose values a failed assert could print."""
    for key in list(os.environ):
        if key.startswith(("ARGUS_PUPPET_", "ARGUS_GPU_")) or key in (
            "ARGUS_CURATOR_URL",
            "ARGUS_CURATOR_API_TOKEN",
            "ARGUS_PLAIN_HTTP_KEY_HOSTS",
            "ARGUS_PEER",
            "ARGUS_BUILD",
        ):
            monkeypatch.delenv(key)
    monkeypatch.setenv("ARGUS_ENV_FILE", "off")


def draw_image(
    w: int = 64, h: int = 48, fmt: str = "PNG", colour: tuple[int, int, int] = (200, 30, 30), **save
) -> bytes:
    """A small picture (a filled rectangle on grey), encoded."""
    img = Image.new("RGB", (w, h), (120, 120, 120))
    ImageDraw.Draw(img).rectangle([w // 4, h // 4, 3 * w // 4, 3 * h // 4], fill=colour)
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save)
    return buf.getvalue()


def person(x: float, y: float, w: float, h: float, score: float = 0.9) -> PersonPose:
    """A person whose keypoints spread over their box, all scored *score*."""
    kp = np.zeros((NUM_KEYPOINTS, 3))
    kp[:, 0] = x + w * np.linspace(0.1, 0.9, NUM_KEYPOINTS)
    kp[:, 1] = y + h * np.linspace(0.1, 0.9, NUM_KEYPOINTS)
    kp[:, 2] = score
    return PersonPose.from_array(kp, bbox=(x, y, w, h), det_score=score)


def provenance(
    *,
    name: str = "fake",
    provider: str = "FakeExecutionProvider",
    package_version: str = "0.0.0",
) -> EstimatorProvenance:
    return EstimatorProvenance(
        name=name,
        detector=registry.model_ref(registry.DEFAULT_DETECTOR),
        pose=registry.model_ref(registry.DEFAULT_POSE),
        provider=provider,
        package_version=package_version,
        det_threshold=0.3,
        nms_iou=0.45,
    )


@dataclass
class FakeEstimator:
    """Returns the same people for every image (scaled to nothing: coordinates as given) and counts calls."""

    people: list[PersonPose] = field(default_factory=lambda: [person(10, 5, 20, 30, 0.8), person(2, 2, 40, 40, 0.6)])
    calls: int = 0
    sizes: list[tuple[int, int]] = field(default_factory=list)
    provider: str | None = "FakeExecutionProvider"
    error: Exception | None = None

    def estimate(self, image: Image.Image) -> list[PersonPose]:
        if self.error is not None:
            raise self.error
        self.calls += 1
        self.sizes.append(image.size)
        return [p.model_copy() for p in self.people]

    def provenance(self) -> EstimatorProvenance:
        return provenance()


@dataclass
class _CountingLease(GpuLease):
    """A lease that asks for the GPU back once it has been checked ``yield_after`` times (never when ``None``)."""

    yield_after: int | None = None
    checks: int = 0

    def should_yield(self) -> bool:
        self.checks += 1
        if self.yield_after is not None and self.checks >= self.yield_after:
            self._yield.set()
        return super().should_yield()


@dataclass
class RecordingCoordinator:
    """A GPU coordinator recording every lease it grants (and every release); can ask for the GPU back."""

    name: str = "recording"
    leases: list[dict[str, Any]] = field(default_factory=list)
    released: int = 0
    yield_after: int | None = None  # the first lease asks to yield at its yield_after-th should_yield() check
    error: Exception | None = None
    handles: list[GpuLease] = field(default_factory=list)

    @contextlib.contextmanager
    def lease(self, **kwargs: Any) -> Iterator[GpuLease]:
        if self.error is not None:
            raise self.error
        self.leases.append(kwargs)
        handle = _CountingLease(yield_after=self.yield_after) if len(self.leases) == 1 else GpuLease()
        self.handles.append(handle)
        try:
            yield handle
        finally:
            self.released += 1

    def alease(self, **kwargs: Any):  # pragma: no cover - puppet leases from threads only
        raise NotImplementedError


def broker_coordinator(status: int, *, token: str = "s3cret-token"):
    """A real cortex BrokerCoordinator in front of a mock broker answering every call with *status*."""
    import httpx
    from argus_cortex.gpu import NullCoordinator
    from argus_cortex.gpu_broker import BrokerCoordinator

    from argus_puppet import gpu

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text=f"refused: {request.headers.get('authorization', '')}")

    return BrokerCoordinator(
        "https://iris.invalid:8120",
        tenant=gpu.TENANT,
        token=token,
        fallback=NullCoordinator(),
        transport=httpx.MockTransport(handler),
        timeout_s=1.0,
    )


@dataclass
class AsgiReply:
    status: int
    body: bytes
    consumed: int  # request-body bytes the app pulled through receive()


def asgi_request(
    app: Any,
    path: str,
    chunks: Iterable[bytes | float],
    *,
    headers: dict[str, str] | None = None,
    method: str = "POST",
) -> AsgiReply:
    """Drive an ASGI *app* directly, streaming *chunks* (a float entry sleeps that long first) as the body.

    TestClient reads a whole request body before calling the app, so it cannot show how much of an over-cap body
    the server pulls; this can. With no ``content-length`` header the body arrives as a chunked upload would."""
    it = iter(chunks)
    consumed = 0
    done = False

    async def receive() -> dict[str, Any]:
        nonlocal consumed, done
        if done:
            await asyncio.sleep(3600)  # nothing more: the client is waiting for the answer
        while True:
            item = next(it, None)
            if isinstance(item, float):
                await asyncio.sleep(item)
                continue
            break
        if item is None:
            done = True
            return {"type": "http.request", "body": b"", "more_body": False}
        consumed += len(item)
        return {"type": "http.request", "body": item, "more_body": True}

    status = 0
    body = bytearray()

    async def send(message: dict[str, Any]) -> None:
        nonlocal status
        if message["type"] == "http.response.start":
            status = message["status"]
        elif message["type"] == "http.response.body":
            body.extend(message.get("body", b""))

    raw_path, _, query = path.partition("?")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": raw_path,
        "raw_path": raw_path.encode(),
        "query_string": query.encode(),
        "root_path": "",
        "headers": [(k.lower().encode(), v.encode()) for k, v in {"host": "testserver", **(headers or {})}.items()],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 80),
    }
    asyncio.run(app(scope, receive, send))
    return AsgiReply(status, bytes(body), consumed)


def megabytes(n: int, head: bytes = b"", tail: bytes = b"") -> Iterator[bytes]:
    """*head*, then *n* MB of zero bytes in 1 MB chunks, then *tail*."""
    yield head
    for _ in range(n):
        yield b"\0" * (1024 * 1024)
    yield tail


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # "testserver" is the Host Starlette's TestClient sends; the Host guard refuses a name nobody listed.
    return Settings(model_dir=tmp_path / "models", device="cpu", trusted_hosts=("testserver",))


def fake_ort(monkeypatch, available=("CPUExecutionProvider",), *, drops_cuda: bool = False):
    """Install a fake ``onnxruntime`` module that records the sessions it builds (and forget what is known about
    CUDA: it is a new onnxruntime). *drops_cuda*: sessions come back without ``CUDAExecutionProvider`` even when it
    was asked for, as the real one does when it cannot create the provider (no driver, no GPU)."""
    from argus_puppet import runtime

    built = []

    class SessionOptions:
        log_severity_level = 2

    class InferenceSession:
        def __init__(self, path, sess_options=None, providers=None):
            self.path, self.providers = path, providers
            built.append(self)

        def get_providers(self):
            names = [p[0] if isinstance(p, tuple) else p for p in self.providers]
            return [n for n in names if not (drops_cuda and n == "CUDAExecutionProvider")]

    mod = types.ModuleType("onnxruntime")
    mod.get_available_providers = lambda: list(available)
    mod.SessionOptions = SessionOptions
    mod.InferenceSession = InferenceSession
    monkeypatch.setitem(sys.modules, "onnxruntime", mod)
    monkeypatch.setattr(runtime, "_cuda_preloaded", True)
    runtime.clear_sessions()
    runtime.reset_cuda_state()
    return built


@pytest.fixture
def fake() -> FakeEstimator:
    return FakeEstimator()


@pytest.fixture
def cuda(monkeypatch) -> None:
    """Make every device hint resolve to CUDA (no real GPU is touched: estimators are fakes)."""
    from argus_puppet import runtime

    monkeypatch.setattr(runtime, "providers", lambda device: [runtime.CUDA, runtime.CPU])
    monkeypatch.setattr(runtime, "cuda_problem", lambda: None)
