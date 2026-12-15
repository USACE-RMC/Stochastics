"""The area-fraction kernel adapter and the dotnet-free import of the archive package and the command line.

``stochastics.gridded.index_kernel`` adapts a scan geometry's ``GeometryGrid`` to the pure-Python
``stochastics.geometry.index_grid`` kernels; ``tests/gridded/test_area_fraction_kernel_rule.py`` checks the
kernels against a NumPy cover rule. The import test runs in a fresh interpreter in which clr
and pythonnet cannot be imported, and imports every module of the archive package and of ``stochastics.cli``.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest


pytest.importorskip("zstandard")

from stochastics.gridded.index_kernel import (
    COVER_TOLERANCE,
    INDEX_GRID_CRS,
    UNIT_WEIGHT_GUARD,
    area_fraction_kernel,
    index_rings,
)
from stochastics.gridded.scan_geometry import FractionKernel, GeometryGrid
from stochastics.geometry import index_grid
from stochastics.geometry.grid import Grid

DYADIC_GRID = GeometryGrid(lat_index0=100, lon_index0=200, rows=20, columns=28, lat_first=40.0625,
                           lon_first=-100.03125, resolution_x=0.0625, resolution_y=0.125)
"""A grid whose origin (-100.0625, 40.0) and resolutions are short binary fractions, so its index map is exact."""

TRIANGLE = [(7.125, 2.375), (11.375, 6.625), (3.625, 8.125)]
"""A watershed in grid index coordinates whose lowest covered cell is not its leftmost one."""

PENTAGON = [(1.125, 0.625), (25.375, 1.875), (26.375, 14.125), (13.875, 19.375), (0.875, 12.625)]
"""A transposition domain in grid index coordinates."""

OPTIONAL_PACKAGES = frozenset({"zstandard", "pyarrow", "psutil", "pyproj", "scipy", "rasterio", "rioxarray", "xarray",
                               "shapely", "pyogrio", "affine"})
"""Packages of the extras: a module that needs one that is absent is reported as skipped, not as a failure."""


def _degrees(vertices: list[tuple[float, float]], grid: GeometryGrid) -> tuple[np.ndarray, np.ndarray]:
    """Map vertices from grid index coordinates to degrees on ``grid``."""
    origin_x, origin_y = grid.index_origin
    return (np.array([origin_x + x * grid.resolution_x for x, _ in vertices]),
            np.array([origin_y + y * grid.resolution_y for _, y in vertices]))


def test_constants_are_those_of_the_index_grid_kernels() -> None:
    """The cover tolerance, the unit-weight guard, and the index grid token are the geometry package's."""
    assert (COVER_TOLERANCE, UNIT_WEIGHT_GUARD, INDEX_GRID_CRS) == (1e-12, 1e-10, "grid-index")
    assert (COVER_TOLERANCE, UNIT_WEIGHT_GUARD, INDEX_GRID_CRS) == (
        index_grid.COVER_TOLERANCE, index_grid.UNIT_WEIGHT_GUARD, index_grid.INDEX_GRID_CRS)


def test_index_rings_map_the_domain_grid_corners_to_integers() -> None:
    """The lower-left corner ``index_origin`` maps to (0, 0) and the upper-right corner to (columns, rows)."""
    corners = (np.array([-100.0625, -98.3125]), np.array([40.0, 42.5]))
    [(x, y)] = index_rings([corners], DYADIC_GRID)
    assert (x.tolist(), y.tolist()) == ([0.0, 28.0], [0.0, 20.0])
    assert index_rings([], DYADIC_GRID) == []


def test_another_grid_type_is_refused_with_the_contract_message() -> None:
    """A ``Grid`` or a shape is not a scan geometry's domain grid."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=20, columns=28, crs="EPSG:4326")
    for other in (grid, (20, 28)):
        with pytest.raises(ValueError, match="grid must be a GeometryGrid"):
            index_rings([], other)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="grid must be a GeometryGrid"):
            area_fraction_kernel([], [], other, np.ones((20, 28), dtype=bool))  # type: ignore[arg-type]


def test_kernel_is_the_index_grid_kernel_on_the_domain_grid() -> None:
    """The adapter returns the fractional kernel of the same rings on the grid at ``index_origin``, as an FractionKernel."""
    watershed, domain = [_degrees(TRIANGLE, DYADIC_GRID)], [_degrees(PENTAGON, DYADIC_GRID)]
    valid = np.ones(DYADIC_GRID.shape, dtype=bool)
    valid[9:11, 14:16] = False
    kernel = area_fraction_kernel(watershed, domain, DYADIC_GRID, valid)
    origin_x, origin_y = DYADIC_GRID.index_origin
    expected = index_grid.fractional_kernel(watershed, domain, Grid(origin_x, origin_y, 0.0625, 0.125, rows=20,
                                                                    columns=28, crs="EPSG:4326"), valid)
    assert isinstance(kernel, FractionKernel)
    assert kernel.home == expected.home == (2, 3)
    assert np.array_equal(kernel.weights, expected.weights)
    assert kernel.weight_sum == expected.weight_sum == float(kernel.weights.sum())
    assert np.array_equal(kernel.valid_full, expected.valid_full)
    assert kernel.valid_full[kernel.home] and kernel.n_valid_full == expected.n_valid_full > 0


def test_guards_keep_their_messages() -> None:
    """An edge a rounding error off a cell edge, an uncovered grid, and an invalid home raise as documented."""
    valid = np.ones(DYADIC_GRID.shape, dtype=bool)
    domain = [_degrees(PENTAGON, DYADIC_GRID)]
    with pytest.raises(ValueError, match="covers no cell"):
        area_fraction_kernel([], domain, DYADIC_GRID, valid)
    with pytest.raises(ValueError, match="valid_cells"):
        area_fraction_kernel([_degrees(TRIANGLE, DYADIC_GRID)], domain, DYADIC_GRID, valid.astype(np.uint8))
    blocked = valid.copy()
    blocked[5, 7] = False
    with pytest.raises(ValueError, match="not a valid placement"):
        area_fraction_kernel([_degrees(TRIANGLE, DYADIC_GRID)], domain, DYADIC_GRID, blocked)
    nudged = [(np.array([2.0, 5.0, 5.0, 2.0]), np.array([3.0, 3.0, 6.0, 6.0]) * (1.0 + 1e-14))]
    origin_x, origin_y = DYADIC_GRID.index_origin
    nudged_degrees = [(origin_x + x * 0.0625, origin_y + y * 0.125) for x, y in nudged]
    with pytest.raises(ValueError, match="watershed weight .* lies within 1e-10 of 1"):
        area_fraction_kernel(nudged_degrees, domain, DYADIC_GRID, valid)


IMPORT_PROGRAM = r"""
import importlib, importlib.abc, json, pkgutil, sys

class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("@BLOCKED@", "clr", "pythonnet", "clr_loader"):
            raise ModuleNotFoundError(f"No module named {name!r} (refused by the dotnet-free import test)", name=name)
        return None

sys.meta_path.insert(0, Refuse())
optional = set(json.loads(sys.argv[1]))
packages = json.loads(sys.argv[2])
imported, skipped, failed = [], {}, {}
names = []
for package in packages:
    module = importlib.import_module(package)
    names.append(package)
    names.extend(info.name for info in pkgutil.walk_packages(module.__path__, package + "."))
for name in names:
    try:
        importlib.import_module(name)
    except ImportError as error:
        # A module that needs an absent extra raises ModuleNotFoundError, or an ImportError chained from one.
        cause = error if isinstance(error, ModuleNotFoundError) else error.__cause__
        root = (getattr(cause, "name", None) or "").split(".")[0]
        (skipped if isinstance(cause, ModuleNotFoundError) and root in optional else failed)[name] = repr(error)
    except Exception as error:
        failed[name] = repr(error)
    else:
        imported.append(name)
dotnet = sorted(name for name in sys.modules if name.split(".")[0] in ("clr", "pythonnet", "clr_loader"))
print(json.dumps({"imported": imported, "skipped": skipped, "failed": failed, "dotnet": dotnet}))
"""


def test_archive_package_and_command_line_import_without_dotnet() -> None:
    """Every module of the archive package and of the command line imports where pythonnet cannot be imported.

    Modules whose extra is not installed (the GDAL-backed mirror modules in the Linux image, which raise an
    ImportError chained from the missing package) are skipped; a module that needs pythonnet at import fails the test.
    """
    completed = subprocess.run([sys.executable, "-c", IMPORT_PROGRAM, json.dumps(sorted(OPTIONAL_PACKAGES)),
                                json.dumps(["stochastics.gridded", "stochastics.cli"])], capture_output=True,
                               text=True, timeout=300)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert report["failed"] == {}
    assert report["dotnet"] == []
    assert "stochastics.gridded.index_kernel" in report["imported"]
    assert "stochastics.gridded.scan_geometry" in report["imported"]
    assert {"stochastics.cli.main", "stochastics.cli.gridded", "stochastics.cli.catalog",
            "stochastics.cli.basin"} <= set(report["imported"])
    assert len(report["imported"]) + len(report["skipped"]) >= 40


def test_kernel_runs_without_dotnet() -> None:
    """The area-fraction kernel of a small geometry is computed in an interpreter that cannot import pythonnet."""
    program = (
        "import importlib.abc, sys\n"
        "class Refuse(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('clr', 'pythonnet'):\n"
        "            raise ModuleNotFoundError(name, name=name)\n"
        "sys.meta_path.insert(0, Refuse())\n"
        "import numpy as np\n"
        "from stochastics.gridded.index_kernel import area_fraction_kernel\n"
        "from stochastics.gridded.scan_geometry import GeometryGrid\n"
        "grid = GeometryGrid(0, 0, 4, 5, 0.5, 0.5, 1.0, 1.0)\n"
        "watershed = [(np.array([1.0, 2.0, 2.0, 1.0]), np.array([1.0, 1.0, 2.0, 2.0]))]\n"
        "domain = [(np.array([0.0, 4.0, 4.0, 0.0]), np.array([0.0, 0.0, 3.0, 3.0]))]\n"
        "kernel = area_fraction_kernel(watershed, domain, grid, np.ones((4, 5), dtype=bool))\n"
        "print(kernel.home, kernel.shape, kernel.n_valid_full, kernel.weight_sum)\n"
    )
    completed = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "(1, 1) (1, 1) 12 1.0"
