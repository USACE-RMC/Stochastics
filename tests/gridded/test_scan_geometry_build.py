"""The geometry command against the published Duwamish inputs (opt-in live reads of the archive)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

for _module in ("zstandard", "scipy", "rasterio", "rioxarray", "xarray", "shapely"):
    pytest.importorskip(_module)


from stochastics.cli.gridded import main  # noqa: E402
from stochastics.gridded.scan_geometry import read_geometry  # noqa: E402

NETWORK = os.environ.get("STOCHASTICS_NETWORK_TESTS", "") == "1"
DUWAMISH = Path(__file__).resolve().parent / "fixtures" / "duwamish"
"""The published Duwamish polygons."""

pytestmark = pytest.mark.skipif(not NETWORK, reason="set STOCHASTICS_NETWORK_TESTS=1 to run live AORC reads")


@pytest.mark.filterwarnings("ignore::PendingDeprecationWarning")
def test_geometry_command_builds_the_published_duwamish_geometry(tmp_path: Path) -> None:
    """The command reports the 21-chunk probe, then builds the published grid and both kernels."""
    basin = DUWAMISH
    out, report = tmp_path / "duwamish.geometry", tmp_path / "geometry-report.json"
    common = ["geometry", "--domain", str(basin / "transposition-domain.geojson"),
              "--watershed", str(basin / "watershed-boundary.geojson"), "--out", str(out),
              "--cache-dir", str(tmp_path / "cache"), "--report", str(report)]
    assert main([*common, "--budget-only"]) == 0
    assert json.loads(report.read_text(encoding="utf-8"))["budget"]["objects_to_fetch"] == 21
    assert main([*common, "--yes"]) == 0
    geometry = read_geometry(out)
    grid, binary, fraction = geometry.grid, geometry.binary, geometry.fraction
    assert (grid.rows, grid.columns, grid.lat_index0, grid.lon_index0) == (748, 465, 2751, 706)
    assert (repr(grid.resolution_x), repr(grid.resolution_y)) == ("0.008332999999993262", "0.008332999999999997")
    assert (binary.shape, binary.home, binary.cell_count) == ((56, 128), (503, 211), 2397)
    assert (binary.n_valid_full, binary.n_valid_stride4) == (92121, 5808)
    assert (fraction.shape, fraction.home, fraction.n_valid_full) == ((56, 128), (503, 211), 90838)
    assert repr(fraction.weight_sum) == "2154.1796090240823"
    assert json.loads(report.read_text(encoding="utf-8"))["geometry"]["fingerprint"] == geometry.fingerprint
