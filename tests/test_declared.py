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


def test_deploy_md_lists_exactly_the_declared_variables() -> None:
    rows = set(re.findall(r"^\| `(ARGUS_\w+)` \|", (ROOT / "docs" / "deploy.md").read_text(encoding="utf-8"), re.M))
    # Two suite names have no row of their own: the ARGUS_PUPPET_AGE_URL and ARGUS_GPU_BROKER_URL rows explain them.
    assert rows == NAMES - {declared.CURATOR_URL.name, declared.PLAIN_HTTP_KEY_HOSTS.name}
