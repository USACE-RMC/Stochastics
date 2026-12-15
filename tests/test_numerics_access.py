"""Numerics is reached through the public ``pynumerics`` API only.

Every tracked Python file under ``src``, ``tests``, ``benchmarks``, ``verification``, ``examples`` and ``packages`` is
parsed (strings are data: a fresh-interpreter program held in a string literal is not an import of this file) and
refused when it

* imports ``clr``, ``pythonnet``, ``clr_loader``, ``System``, ``Numerics`` or ``rmc_numerics`` (the former name of ``pynumerics``), at any depth of the module;
* imports a private ``pynumerics`` module or name (``pynumerics._util``, ``from pynumerics import _marshal``);
* names one of those modules to ``importlib.import_module`` or ``__import__``;
* calls a .NET member through a wrapper's ``.net`` attribute (``x.net.Method``), or keeps the raw .NET object a
  wrapper's ``.net`` holds (``probe = x.net``) to call it later.

A ``System`` import inside a guard that runs only when pythonnet is already loaded (``if "clr" in sys.modules``) is a
confinement probe, which reports what an earlier step loaded, and is allowed. Two files are accepted exceptions,
each named with its reason in ``ALLOWED``; the gate fails when an exception is no longer needed, so the list cannot
grow stale.
"""

from __future__ import annotations

import ast
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
"""The repository root."""

SCANNED = ("src", "tests", "benchmarks", "verification", "examples", "packages")
"""The trees the gate scans."""

FORBIDDEN = frozenset({"clr", "pythonnet", "clr_loader", "System", "Numerics", "rmc_numerics"})
"""Top-level modules no scanned file may import."""

ALLOWED: dict[tuple[str, str], str] = {
    ("src/stochastics/frequency/fit.py", "raw .NET object"):
        "The GEV quantile fit keeps one Numerics GeneralizedExtremeValue and its .NET probability array across "
        "the shape search, so a trial costs one InverseCDF call and no marshal (a measured hot path; an "
        "accepted .NET exception).",
    ("tests/test_foundation_primitives.py", "import System"):
        "The .NET base-class-library references (BinaryWriter, DateTime, Math) that pin the package's pure-Python "
        "replays of .NET conventions (an accepted .NET exception).",
}
"""The accepted exceptions: ``(path, rule)`` to the reason it is accepted."""


@dataclass(frozen=True)
class Finding:
    """One refused construct."""

    path: str
    line: int
    rule: str
    text: str


def _guards_pythonnet(test: ast.expr) -> bool:
    """Whether an ``if`` test checks that ``clr`` or ``pythonnet`` is already in ``sys.modules``."""
    for node in ast.walk(test):
        if isinstance(node, ast.Compare) and any(isinstance(op, ast.In) for op in node.ops):
            left = node.left
            right = node.comparators[0] if node.comparators else None
            if (isinstance(left, ast.Constant) and left.value in ("clr", "pythonnet")
                    and isinstance(right, ast.Attribute) and right.attr == "modules"):
                return True
    return False


def _private_pynumerics(module: str) -> bool:
    parts = module.split(".")
    return parts[0] == "pynumerics" and any(part.startswith("_") for part in parts[1:])


def scan(source: str, path: str) -> list[Finding]:
    """Return the refused constructs of one Python source.

    Parameters
    ----------
    source : str
        The file's text.
    path : str
        The repository-relative path recorded in each finding.

    Returns
    -------
    list of Finding
        Every refused construct, in source order.
    """
    tree = ast.parse(source, filename=path)
    probes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and _guards_pythonnet(node.test):
            for inner in node.body:
                for child in ast.walk(inner):
                    if isinstance(child, (ast.Import, ast.ImportFrom)):
                        probes.add(id(child))
    found: list[Finding] = []

    def add(node: ast.AST, rule: str, text: str) -> None:
        found.append(Finding(path, getattr(node, "lineno", 0), rule, text))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in FORBIDDEN and id(node) not in probes:
                    add(node, f"import {top}", alias.name)
                elif _private_pynumerics(alias.name):
                    add(node, "private pynumerics", alias.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top = node.module.split(".")[0]
            if top in FORBIDDEN and id(node) not in probes:
                add(node, f"import {top}", node.module)
            elif _private_pynumerics(node.module):
                add(node, "private pynumerics", node.module)
            elif node.module == "pynumerics" and any(a.name.startswith("_") for a in node.names):
                add(node, "private pynumerics", ", ".join(a.name for a in node.names))
        elif isinstance(node, ast.Call):
            function = node.func
            name = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")
            if name in ("import_module", "__import__") and node.args and isinstance(node.args[0], ast.Constant) \
                    and isinstance(node.args[0].value, str):
                module = node.args[0].value
                if module.split(".")[0] in FORBIDDEN or _private_pynumerics(module):
                    add(node, "dynamic import", module)
        elif isinstance(node, ast.Attribute):
            inner = node.value
            if isinstance(inner, ast.Attribute) and inner.attr == "net" and node.attr[:1].isupper():
                add(node, "raw .NET call", f".net.{node.attr}")
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Attribute) \
                and node.value.attr == "net":
            add(node, "raw .NET object", ast.unparse(node.value))
    return sorted(found, key=lambda f: (f.line, f.rule))


def _tracked() -> list[str]:
    """Return the tracked Python files of the scanned trees (the working tree's copies)."""
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", *SCANNED],
                            cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    return sorted(p for p in listed if p.endswith(".py") and (ROOT / p).is_file())


def test_no_file_reaches_numerics_outside_the_public_api() -> None:
    findings = [f for path in _tracked() for f in scan((ROOT / path).read_text(encoding="utf-8"), path)]
    refused = [f for f in findings if (f.path, f.rule) not in ALLOWED]
    assert refused == [], "\n".join(f"{f.path}:{f.line}: {f.rule}: {f.text}" for f in refused)
    used = {(f.path, f.rule) for f in findings}
    assert used == set(ALLOWED), f"accepted exceptions no longer needed: {sorted(set(ALLOWED) - used)}"


def test_every_accepted_exception_is_marked_at_its_site() -> None:
    assert len(ALLOWED) == 2
    for (path, _), reason in ALLOWED.items():
        assert "accepted .NET exception" in reason, path
        assert "accepted .NET exception" in (ROOT / path).read_text(encoding="utf-8"), path


def test_the_gate_refuses_planted_violations() -> None:
    planted = "\n".join([
        "import clr",
        "import pythonnet as p",
        "from System import Math",
        "import Numerics.Distributions",
        "from rmc_numerics import distributions",
        "from pynumerics._util import namespace",
        "from pynumerics import _marshal",
        "import importlib",
        "importlib.import_module('Numerics.Data')",
        "__import__('clr_loader')",
        "value = distribution.net.ParametersFromLinearMoments(moments)",
        "probe = distribution.net",
    ])

    rules = [f.rule for f in scan(planted, "planted.py")]

    assert rules == ["import clr", "import pythonnet", "import System", "import Numerics", "import rmc_numerics", "private pynumerics", "private pynumerics",
                     "dynamic import", "dynamic import", "raw .NET call", "raw .NET object"]


def test_the_gate_allows_the_public_api_strings_and_confinement_probes() -> None:
    allowed = "\n".join([
        "import sys",
        "from pynumerics.distributions import GeneralizedExtremeValue",
        "from pynumerics.marshal import to_net_doubles",
        "gev = GeneralizedExtremeValue(0.0, 1.0, 0.1)",
        "moments = gev.linear_moments_from_parameters(gev.parameters)",
        "program = 'import pythonnet; import clr'",
        "def table(self):",
        "    return self._table.net",
        "def loaded():",
        "    if 'clr' in sys.modules or 'pythonnet' in sys.modules:",
        "        import System",
        "        return System.AppDomain.CurrentDomain.GetAssemblies()",
    ])

    assert scan(allowed, "allowed.py") == []


def test_the_confinement_probes_stay_allowed() -> None:
    """The guards that report whether pythonnet was loaded keep their System import inside the guard."""
    probe = "packages/stochastics-model-api/tests/confinement_probe.py"
    if not (ROOT / "packages").is_dir():
        pytest.skip("the service packages are not in this tree (an installed library without the repository)")
    source = (ROOT / probe).read_text(encoding="utf-8")
    assert "import System" in source
    assert scan(source, probe) == []
