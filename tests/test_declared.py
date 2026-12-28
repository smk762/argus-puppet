"""The declared settings (``argus_puppet.declared``) are every variable puppet reads, and the docs list the same ones.

``.env.example`` itself is compared by CI's ``--env-example ... --check``.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from argus_puppet import declared

ROOT = Path(__file__).resolve().parent.parent
NAMES = {s.name for s in declared.SETTINGS}


def test_puppet_reads_no_variable_outside_the_declared_list() -> None:
    """No ``os.environ``, ``os.getenv`` or ``argus_cortex.settings.get`` in the package: only ``Setting.get``."""
    found = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                (isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"))
                or (
                    isinstance(node, ast.ImportFrom)
                    and (
                        (node.module == "os" and {a.name for a in node.names} & {"environ", "getenv"})
                        or (node.module == "argus_cortex" and "settings" in {a.name for a in node.names})
                        or (
                            node.module == "argus_cortex.settings" and {a.name for a in node.names} & {"get", "get_int"}
                        )
                    )
                )
                or (isinstance(node, ast.Import) and "argus_cortex.settings" in {a.name for a in node.names})
            ):
                found.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not found, f"read these through argus_puppet.declared: {found}"


def _mentions(row: str, name: str) -> bool:
    """Whether *row* names the variable *name* itself: a longer name that starts with it does not count."""
    return f"`{name}`" in row


def test_a_longer_name_does_not_count_as_a_mention() -> None:
    assert not _mentions("| `ARGUS_CACHE_DIR` | where `ARGUS_CACHE_DIR_OLD` went |", "ARGUS_CACHE")
    assert _mentions("| `ARGUS_CACHE_DIR` | unset: `ARGUS_CACHE` is used |", "ARGUS_CACHE")


def test_deploy_md_lists_exactly_the_declared_variables() -> None:
    """Every declared name has a deploy.md row, except ``declared.DOC_ROW_EXEMPT``.

    That list is the only exemption: each pair is a suite name with no row of its own, and the row that explains it.
    Deriving the subtraction from the list keeps a comment from exempting different variables, and a name whose
    explaining row does not mention it is not exempt — missing documentation fails the check.
    """
    text = (ROOT / "docs" / "deploy.md").read_text(encoding="utf-8")
    rows = {match.group(1): match.group(0) for match in re.finditer(r"^\| `(ARGUS_\w+)` \|.*$", text, re.M)}
    assert hasattr(declared, "DOC_ROW_EXEMPT"), (
        "doc-sync exemptions must be the reviewed declared.DOC_ROW_EXEMPT list, not a second set"
    )
    exempt = {setting.name for setting, _explained_by in declared.DOC_ROW_EXEMPT}
    assert set(rows) == NAMES - exempt
    for setting, explained_by in declared.DOC_ROW_EXEMPT:
        assert explained_by.name in rows, f"{setting.name} is exempt only because {explained_by.name} documents it"
        assert _mentions(rows[explained_by.name], setting.name), (
            f"{explained_by.name}'s row must explain {setting.name}; a silent exemption hides missing documentation"
        )
