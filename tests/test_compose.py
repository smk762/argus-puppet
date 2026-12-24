"""compose.yaml carries the discovery labels argus-iris's agents read (argus_cortex.service)."""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from argus_cortex.peers import PEER_NAME_PATTERN
from argus_cortex.service import HEALTH_LABEL, PEER_ENV, PEER_LABEL, PORT_LABEL, SERVICE_LABEL

from argus_puppet.config import DEFAULT_PORT
from argus_puppet.server.app import SERVICE

COMPOSE = Path(__file__).resolve().parent.parent / "compose.yaml"


def test_both_services_carry_the_discovery_labels() -> None:
    services = yaml.safe_load(COMPOSE.read_text())["services"]
    # The GPU service keeps its argus-iris tenant's name: iris attributes its VRAM by it.
    assert set(services) == {"puppet", "argus-puppet"}
    for name, service in services.items():
        labels = service["labels"]
        assert labels == {
            PEER_LABEL: "puppet",
            SERVICE_LABEL: SERVICE,
            HEALTH_LABEL: "/health",
            PORT_LABEL: str(DEFAULT_PORT),
        }, name
        assert re.fullmatch(PEER_NAME_PATTERN, labels[PEER_LABEL])
        assert service["environment"][PEER_ENV] == labels[PEER_LABEL], name
        assert any(str(p).endswith(f":{labels[PORT_LABEL]}") for p in service["ports"]), name


def _volume_target(entry: object) -> str:
    """Return the container target path of a short-form string or long-form dict compose volume entry."""
    if isinstance(entry, dict):
        return str(entry.get("target", ""))
    parts = str(entry).split(":")
    return parts[1] if len(parts) >= 2 else parts[0]


def test_both_services_mount_the_suite_directory_and_join_its_group() -> None:
    # The directory, not the file (cortex ADR-0009): a file bind-mount owned by the host user is unreadable by uid
    # 10001, and the file is root:argus 640, read through the argus group (gid 8120).
    services = yaml.safe_load(COMPOSE.read_text())["services"]
    for name, service in services.items():
        assert "/etc/argus:/etc/argus:ro" in service["volumes"], name
        assert not any(_volume_target(v).rstrip("/").endswith("/suite.env") for v in service["volumes"]), name
        assert "8120" in [str(g) for g in service["group_add"]], name
