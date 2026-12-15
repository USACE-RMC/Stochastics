"""GDAL-backed geometry libraries and the .NET runtime pynumerics hosts share one Python process.

The ``geo`` extra loads GDAL (through rasterio) and GEOS (through shapely) into the process that hosts
the .NET runtime ``pynumerics`` starts. These tests use both native stacks in one process, in both load orders, and
check that GDAL's all-touched mask of an axis-aligned rectangle marks exactly the cells the package rasterizer covers.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

rasterio_features = pytest.importorskip("rasterio.features")
rasterio_transform = pytest.importorskip("rasterio.transform")
shapely_geometry = pytest.importorskip("shapely.geometry")

from pynumerics.distributions import standard_cdf  # noqa: E402
from stochastics.geometry import Grid, rasterize  # noqa: E402
from stochastics.geometry.spatial import make_polygon, mask_to_dense  # noqa: E402

ROWS, COLUMNS = 20, 30
X0, X1, Y0, Y1 = 2.5, 7.5, 3.5, 8.5


def _all_touched_mask_bottom_up() -> np.ndarray:
    """Return GDAL's all-touched mask of the rectangle with row 0 at the bottom."""
    transform = rasterio_transform.from_origin(0.0, float(ROWS), 1.0, 1.0)
    rectangle = shapely_geometry.box(X0, Y0, X1, Y1)
    mask = rasterio_features.geometry_mask(
        [rectangle], out_shape=(ROWS, COLUMNS), transform=transform, all_touched=True, invert=True)
    return mask[::-1]


@pytest.mark.filterwarnings("ignore:Use `@` matmul instead of `\\*` mul operator:PendingDeprecationWarning")
def test_all_touched_mask_matches_the_rasterizer_coverage_in_one_process() -> None:
    """rasterio, loaded at collection before the runtime, and the rasterizer agree on the covered cells."""
    assert standard_cdf(0.0) == 0.5  # the .NET runtime is up in this process
    touched = _all_touched_mask_bottom_up()
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=ROWS, columns=COLUMNS, crs="LOCAL")
    polygon = make_polygon([(np.array([X0, X1, X1, X0]), np.array([Y0, Y0, Y1, Y1]))])
    covered = np.asarray(mask_to_dense(rasterize(polygon, grid))) > 0.0
    assert int(touched.sum()) == 36
    np.testing.assert_array_equal(touched, covered)


def test_runtime_started_before_gdal_in_a_fresh_process() -> None:
    """Starting the .NET runtime before loading GDAL also works.

    pytest imports this module, and with it rasterio, before the first test starts the runtime, so the in-process test
    above covers the GDAL-first order.
    """
    program = (
        "import numpy as np\n"
        "from pynumerics.distributions import standard_cdf\n"
        "assert standard_cdf(0.0) == 0.5\n"
        "import rasterio.features, rasterio.transform, shapely.geometry\n"
        "from stochastics.geometry import Grid, rasterize\n"
        "from stochastics.geometry.spatial import make_polygon\n"
        "transform = rasterio.transform.from_origin(0.0, 4.0, 1.0, 1.0)\n"
        "touched = rasterio.features.geometry_mask([shapely.geometry.box(0.5, 0.5, 2.5, 2.5)], out_shape=(4, 4),\n"
        "                                          transform=transform, all_touched=True, invert=True)\n"
        "grid = Grid(0.0, 0.0, 1.0, 1.0, rows=4, columns=4, crs='LOCAL')\n"
        "polygon = make_polygon([(np.array([0.5, 2.5, 2.5, 0.5]), np.array([0.5, 0.5, 2.5, 2.5]))])\n"
        "print(int(touched.sum()), float(rasterize(polygon, grid).total_area))\n"
    )
    completed = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "9 4.0"
