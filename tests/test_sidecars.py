"""Tests for sidecar discovery and loading."""

from __future__ import annotations

from pathlib import Path

from argus_puppet.sidecars import find_sidecars


def test_find_sidecars_skips_hidden_names(tmp_path: Path) -> None:
    visible = tmp_path / "a.pose.json"
    visible.write_text("{}", encoding="utf-8")
    nested = tmp_path / "sub" / "b.pose.json"
    nested.parent.mkdir()
    nested.write_text("{}", encoding="utf-8")
    hidden_file = tmp_path / ".hidden.pose.json"
    hidden_file.write_text("{}", encoding="utf-8")
    trash = tmp_path / ".trash" / "c.pose.json"
    trash.parent.mkdir()
    trash.write_text("{}", encoding="utf-8")
    backup = tmp_path / "sub" / ".backup" / "d.pose.json"
    backup.parent.mkdir()
    backup.write_text("{}", encoding="utf-8")

    assert find_sidecars(tmp_path, recursive=True) == [visible, nested]
    assert find_sidecars(tmp_path, recursive=False) == [visible]


def test_find_sidecars_skips_symlinked_directories(tmp_path: Path) -> None:
    root = tmp_path / "set"
    root.mkdir()
    visible = root / "a.pose.json"
    visible.write_text("{}", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "b.pose.json").write_text("{}", encoding="utf-8")
    (root / "linked").symlink_to(outside)

    assert find_sidecars(root, recursive=True) == [visible]
