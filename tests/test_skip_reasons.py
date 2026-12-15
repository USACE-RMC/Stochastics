"""Every skip in the suite carries a reason from an allow-list, so a default run skips only what is meant to skip.

A default run (``pytest -q -rs``) skips only the opt-ins (live network reads and the Docker-backed services, each
named in ``docs/development/testing.md`` or, for the service packages, ``packages/README.md``), tests held to one platform, and tests that need a part of the repository
an installed library lacks. This test reads every test module's syntax tree and collects each ``pytest.skip``,
``pytest.importorskip``, ``pytest.mark.skip`` and ``pytest.mark.skipif`` with its reason, written as source. A reason
outside ``ALLOWED`` fails it: a new skip is either one of these kinds, added here with its kind, or a test to fix.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
GUIDE = ROOT / "docs" / "development" / "testing.md"
SERVICES = ROOT / "packages" / "tests"
"""The service packages' tests, in a tree that keeps the service packages beside the library."""
SERVICE_GUIDE = ROOT / "packages" / "README.md"

OPT_IN = "opt-in"
PLATFORM = "platform"
TREE = "repository tree"
RUNTIME = "runtime tool"
DEPENDENCY = "optional dependency"

ALLOWED: dict[str, str] = {
    # Live reads and Docker-backed services, each documented in the testing guide.
    "'set STOCHASTICS_NETWORK_TESTS=1 to run live AORC reads'": OPT_IN,
    "'set STOCHASTICS_NETWORK_TESTS=1 to run live Atlas 14 reads'": OPT_IN,
    "'set STOCHASTICS_S3_EMULATOR=1 with Docker and the moto server image to run the emulator tests'": OPT_IN,
    # Platform-only behaviour, and bit-for-bit pins recorded on the export platform or its library builds.
    "'POSIX creation mode bits are not available on Windows'": PLATFORM,
    "'msvcrt.locking is Windows-only'": PLATFORM,
    "'Holding a file open against writing needs Windows sharing modes.'": PLATFORM,
    "'Only Windows refuses to rename a file over a read-only file.'": PLATFORM,
    "'the pins are recorded on the export platform (Windows)'": PLATFORM,
    "'the transform and fingerprint are pinned on the export platform, whose C runtime recorded them (the cells "
    "above match exactly)'": PLATFORM,
    "f'no identities were recorded on {platform_key()}'": PLATFORM,
    "f'the template-draw pins were recorded on win32; the identity-file pins cover {sys.platform}'": PLATFORM,
    "f'the transform and fingerprint are pinned under GDAL {recording_gdal}; this environment has GDAL "
    "{rasterio.__gdal_version__} (the cells above match exactly)'": PLATFORM,
    "f'{name}: its PROJ-derived values were recorded under PROJ {RECORDING_PROJ}; this environment runs PROJ "
    "{PROJ_VERSION}, so they compare exactly only under the recording build'": PLATFORM,
    # Parts of the repository an installed library (a wheel, without the checkout) does not have.
    "'the service packages are not in this tree (an installed library without the repository)'": TREE,
    "'no git checkout here (an installed library without the repository)'": TREE,
    "'the examples are not in this tree (an installed library without the repository)'": TREE,
    "'the workflow example is not in this tree (an installed library without the repository)'": TREE,
    "'the example script is not in this tree (an installed library without the repository)'": TREE,
    # A module of an extra the installation lacks (the gate installs every extra; see the testing guide).
    "f'{dotted} needs {error.name}, an optional dependency that is not installed'": DEPENDENCY,
    "f'{module_name} needs {OPTIONAL_DEPENDENCIES[module_name]}, which is not installed.'": DEPENDENCY,
}
"""Each accepted reason, as its source text (string literals in ``ast.unparse`` form), and its kind."""

SERVICE_ALLOWED: dict[str, str] = {
    # The service examples against running services, documented in packages/README.md.
    "'set STOCHASTICS_POSTGRES=1 with Docker (or MODEL_JOBS_TEST_DATABASE_URL) to run the service examples'": OPT_IN,
    # Tools the Postgres-backed R example also needs, checked only inside that opt-in.
    "'Rscript is not installed (set RSCRIPT to its path)'": RUNTIME,
    "'the R packages jsonlite and digest are not installed'": RUNTIME,
    "'the curl command line is not installed'": RUNTIME,
    "'the service packages are not installed beside the library (packages/README.md)'": TREE,
}
"""The accepted reasons of the service packages' tests, which a tree without ``packages/`` does not hold."""

if SERVICES.is_dir():
    ALLOWED |= SERVICE_ALLOWED

OPTIONAL_MODULES = {
    "arch", "duckdb", "h5netcdf", "hecdss", "matplotlib", "netCDF4", "openpyxl", "pandas", "psutil", "pyarrow",
    "pynumerics", "pyogrio", "pyproj", "pystac", "rasterio", "rioxarray", "scipy", "shapely", "stochastics", "xarray",
    "zstandard",
}
"""Top-level modules a bare ``importorskip`` may name: the library itself (not a module of it, whose failure to import
is a bug to see) and the dependencies its extras declare."""

DYNAMIC_IMPORTS = {"_module", "module_name", "name"}
"""Variables a bare ``importorskip`` may take, each looping over modules of ``OPTIONAL_MODULES``."""

SKIPS = ("pytest.skip", "pytest.importorskip", "pytest.mark.skip", "pytest.mark.skipif")
MARKS = ("pytest.mark.skip", "pytest.mark.skipif")
INDIRECT = ("pytest.skip.Exception", "unittest.skip", "unittest.skipIf", "unittest.skipUnless", "unittest.SkipTest")
"""Skip forms the suite does not use; each is reported, so a skip cannot pass the list by its spelling."""


def _scan(source: str, where: str) -> list[tuple[str, int, str, str | None]]:
    """``(file, line, call, reason source)`` of every skip in one module's source; the reason is None when it has none.

    A bare ``importorskip`` gives ``"import <module source>"``; an alias of ``pytest`` or of a skip function, a
    ``unittest`` skip, ``skipTest`` or ``pytest.skip.Exception`` gives the call ``"indirect"``.
    """
    found = []
    tree = ast.parse(source)
    callees = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(where, node.lineno, "indirect", f"import {alias.name} as {alias.asname}") for alias in node.names
                      if alias.name in ("pytest", "unittest") and alias.asname not in (None, alias.name)]
        elif isinstance(node, ast.ImportFrom) and node.module in ("pytest", "unittest", "_pytest.outcomes"):
            found += [(where, node.lineno, "indirect", f"from {node.module} import {alias.name}") for alias in node.names
                      if "skip" in alias.name.lower() or alias.name in ("mark", "SkipTest")]
        elif isinstance(node, ast.Attribute):
            text = ast.unparse(node)
            if text in INDIRECT or node.attr == "skipTest":
                found.append((where, node.lineno, "indirect", text))
            elif text in MARKS and id(node) not in callees:
                found.append((where, node.lineno, text, None))  # a bare decorator or assignment: no reason
        if not isinstance(node, ast.Call) or ast.unparse(node.func) not in SKIPS:
            continue
        call = ast.unparse(node.func)
        reason = next((k.value for k in node.keywords if k.arg in ("reason", "msg")), None)
        if reason is None and call in ("pytest.skip", "pytest.mark.skip") and node.args:
            reason = node.args[0]
        if reason is None and call == "pytest.mark.skipif" and len(node.args) > 1:
            reason = node.args[1]
        if call == "pytest.importorskip" and reason is None:
            found.append((where, node.lineno, call, "import " + ast.unparse(node.args[0])))
        else:
            found.append((where, node.lineno, call, None if reason is None else ast.unparse(reason)))
    return found


def skips() -> list[tuple[str, int, str, str | None]]:
    """Every skip in the tests (``_scan`` over each module)."""
    found = []
    for path in sorted([*TESTS.rglob("*.py"), *(SERVICES.rglob("*.py") if SERVICES.is_dir() else [])]):
        found += _scan(path.read_text(encoding="utf-8"), path.relative_to(ROOT).as_posix())
    return found


def offenders(found: list[tuple[str, int, str, str | None]]) -> list[str]:
    """The skips outside the allow-list."""
    bad = []
    for where, line, call, reason in found:
        if call == "indirect":
            bad.append(f"{where}:{line}: {reason} (write the skip as pytest.skip, importorskip or a skip mark)")
        elif reason is None:
            bad.append(f"{where}:{line}: {call} without a reason")
        elif reason.startswith("import "):
            target = reason.removeprefix("import ")
            module = target.strip("'\"")
            allowed = (target in DYNAMIC_IMPORTS or module == "stochastics"
                       or (module.split(".")[0] in OPTIONAL_MODULES and not module.startswith("stochastics.")))
            if not allowed:
                bad.append(f"{where}:{line}: importorskip of {target}")
        elif reason not in ALLOWED:
            bad.append(f"{where}:{line}: {reason}")
    return bad


def test_the_scan_finds_the_suites_skips():
    calls = {call for _, _, call, _ in skips()}
    assert {"pytest.skip", "pytest.importorskip", "pytest.mark.skipif"} <= calls


def test_every_skip_has_an_allowed_reason():
    bad = offenders(skips())
    assert not bad, "skip reasons outside the allow-list:\n" + "\n".join(bad)


def test_the_scan_reports_every_way_of_writing_a_new_skip():
    source = """
import pytest
import pytest as pt
import unittest
from pytest import skip
from unittest import skipIf

@pytest.mark.skip
def a(): pass

@pytest.mark.skip("a new reason")
def b(): pass

@pytest.mark.skipif(True, "another reason")
def c(): pass

def d():
    pytest.skip("a third reason")
    pytest.importorskip("stochastics.gridded")
    pytest.importorskip("requests")
    raise pytest.skip.Exception("x")

class E(unittest.TestCase):
    def test(self):
        self.skipTest("x")

pytestmark = pytest.mark.skipif
"""
    bad = offenders(_scan(source, "case.py"))
    assert len(bad) == 12, bad


def test_every_allowed_reason_is_still_used():
    used = {reason for _, _, _, reason in skips()}
    assert not set(ALLOWED) - used, f"allowed reasons no test uses: {sorted(set(ALLOWED) - used)}"


def test_every_opt_in_is_documented_in_the_testing_guide():
    def opt_ins(reasons: dict[str, str]) -> set[str]:
        return {v for reason, kind in reasons.items() if kind == OPT_IN for v in re.findall(r"[A-Z][A-Z0-9_]{4,}", reason)}

    library = opt_ins({k: v for k, v in ALLOWED.items() if k not in SERVICE_ALLOWED})
    assert library == {"STOCHASTICS_NETWORK_TESTS", "STOCHASTICS_S3_EMULATOR"}
    guide = GUIDE.read_text(encoding="utf-8")
    assert all(f"`{variable}" in guide for variable in library), [v for v in library if f"`{v}" not in guide]
    if SERVICES.is_dir():
        services = opt_ins(SERVICE_ALLOWED)
        assert services == {"STOCHASTICS_POSTGRES", "MODEL_JOBS_TEST_DATABASE_URL"}
        guide = SERVICE_GUIDE.read_text(encoding="utf-8")
        assert all(f"`{variable}" in guide for variable in services), [v for v in services if f"`{v}" not in guide]
