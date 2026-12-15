"""Importing the package never starts .NET, and no source imports .NET directly.

The package reaches .NET only through ``pynumerics`` (RMC.Numerics), which starts the runtime at the first call,
never at import. The first test imports every module of the package in an interpreter whose import system refuses
``clr``, ``pythonnet`` and ``clr_loader`` (modules whose optional extra is absent, as in the Linux image, are
skipped, not failed); the second reads every source file and refuses any direct import of those packages or of the
.NET namespaces (``System``, ``Numerics``): .NET is reached through the ``pynumerics`` wrappers only.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

from gridded.test_index_kernel import IMPORT_PROGRAM, OPTIONAL_PACKAGES

SOURCE = Path(__file__).resolve().parents[1] / "src" / "stochastics"
"""The package sources."""

DOTNET_ROOTS = frozenset({"clr", "pythonnet", "clr_loader", "System", "Numerics"})
"""Top-level names a direct .NET import would name."""


def test_every_module_imports_without_dotnet() -> None:
    completed = subprocess.run([sys.executable, "-c", IMPORT_PROGRAM, json.dumps(sorted(OPTIONAL_PACKAGES)),
                                json.dumps(["stochastics"])], capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert report["failed"] == {}
    assert report["dotnet"] == []
    modules = {path.relative_to(SOURCE.parent).with_suffix("").as_posix().replace("/", ".").removesuffix(".__init__")
               for path in SOURCE.rglob("*.py") if path.name != "__main__.py"}
    assert modules - {"stochastics.gridded.__main__"} <= set(report["imported"]) | set(report["skipped"])
    assert len(report["imported"]) >= 100


def test_no_source_imports_dotnet_directly() -> None:
    found = []
    for path in sorted(SOURCE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else [])
            found += [f"{path.relative_to(SOURCE.parent).as_posix()}:{node.lineno}: {name}" for name in names
                      if name.split(".")[0] in DOTNET_ROOTS]
    assert found == []
