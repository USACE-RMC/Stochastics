"""Build the 4-km SHG sampling map of the reference domain and write it as ``test-domain.shg4k``.

The map is built by ``stochastics.gridded.mirror.extract.build_sampling_map`` from ``inputs.npz``
and ``domain.geojson`` (copied byte for byte from the stormhub DSS reference set) for 6-hour
windows, the duration of the reference storms. The scan geometry it is built for has the grid of
stormhub's domain clip; its kernels and probe are placeholders, because extraction reads only the
grid, the domain digest and the fingerprint. Building the map needs the ``geo`` extra (GDAL);
reading it and extracting storms need only ``zstandard``.

Run from this directory with ``python make_sampling_map.py``. The map's ``environment`` field
records the GDAL, PROJ and Python package versions that computed it.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401 - registers the rio accessor
import shapely.geometry
import xarray

from stochastics.gridded.mirror.extract import build_sampling_map, write_sampling_map
from stochastics.gridded.mirror.geometry import label_window, read_polygon_feature
from stochastics.gridded.scan_geometry import (
    BinaryKernel,
    FractionKernel,
    GeometryGrid,
    GeometryProbe,
    ScanGeometry,
    SourceFile,
)

HERE = Path(__file__).resolve().parent
DURATION_HOURS = 6
STEP = 1.0 / 120.0


def domain_grid(latitudes: np.ndarray, longitudes: np.ndarray, domain_path: Path) -> GeometryGrid:
    """Return the grid of stormhub's ``clip(all_touched=True, drop=True)`` of the domain over the label window."""
    feature = read_polygon_feature(domain_path)
    polygon = shapely.geometry.Polygon(feature["coordinates"][0], feature["coordinates"][1:])
    window = label_window(latitudes, longitudes, polygon.bounds)
    height, width = window.shape
    labels = xarray.DataArray(np.zeros((height, width)), dims=("latitude", "longitude"),
                              coords={"latitude": latitudes[window.lat_start : window.lat_stop],
                                      "longitude": longitudes[window.lon_start : window.lon_stop]})
    clipped = labels.rio.write_crs("EPSG:4326").rio.clip([polygon], all_touched=True, drop=True)
    lat_index0 = int(np.searchsorted(latitudes, clipped["latitude"].to_numpy()[0]))
    lon_index0 = int(np.searchsorted(longitudes, clipped["longitude"].to_numpy()[0]))
    rows, columns = (int(size) for size in clipped.shape)
    return GeometryGrid(lat_index0=lat_index0, lon_index0=lon_index0, rows=rows, columns=columns,
                        lat_first=float(latitudes[lat_index0]), lon_first=float(longitudes[lon_index0]),
                        resolution_x=STEP, resolution_y=STEP)


def scan_geometry(grid: GeometryGrid, domain: SourceFile) -> ScanGeometry:
    """Return a scan geometry over a grid with a placeholder one-cell kernel valid everywhere."""
    mask = np.ones((1, 1), dtype=bool)
    placements = np.ones(grid.shape, dtype=bool)
    stride4 = np.zeros_like(placements)
    stride4[::4, ::4] = True
    return ScanGeometry(grid=grid, domain=domain, watershed=SourceFile("watershed.geojson", "0" * 64),
                        probe=GeometryProbe(2015, "2015-12-31T19:00:00", "2016-01-01T06:00:00", 12),
                        valid_cells=np.ones(grid.shape, dtype=bool),
                        binary=BinaryKernel(mask, 0, 0, placements, stride4),
                        fraction=FractionKernel(mask.astype(np.float64), 0, 0, 1.0, placements),
                        watershed_centroid=(grid.lon_first, grid.lat_first))


def main() -> None:
    """Write ``test-domain.shg4k`` beside this script."""
    with np.load(HERE / "inputs.npz") as inputs:
        latitudes, longitudes = inputs["latitude"], inputs["longitude"]
    domain_path = HERE / "domain.geojson"
    grid = domain_grid(latitudes, longitudes, domain_path)
    geometry = scan_geometry(grid, SourceFile.from_path(domain_path))
    sampling_map = build_sampling_map(geometry, domain_path, latitudes, longitudes, band_count=DURATION_HOURS)
    target = HERE / "test-domain.shg4k"
    shutil.rmtree(target, ignore_errors=True)
    write_sampling_map(target, sampling_map)
    print(sampling_map.extent, sampling_map.sampled_cells, dict(sampling_map.environment))


if __name__ == "__main__":
    main()
