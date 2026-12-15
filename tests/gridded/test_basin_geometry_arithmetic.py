"""Basin preparation: ``prepare_basin``'s rasterization against both of the package's arithmetics.

``stochastics.gridded.basin_geometry.prepare_basin`` rasterizes its rings on the basin's grid-index grid with the
archive's ``area-fraction`` arithmetic (contracts §2.6: shoelace sums on the index coordinates,
``_rasterize(..., cell_local=False)``), which is defined by the package. Each case
prepares a basin (an irregular many-vertex watershed with a hole and a disjoint part, on an AORC-like geographic
lattice) and checks two things on the same index rings and grid: the basin's fractions equal the archive arithmetic
bit for bit; and the archive arithmetic and the public cell-local ``rasterize`` agree within 1e-11 of a cell on the
same cells.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from stochastics.gridded.basin_geometry import prepare_basin
from stochastics.gridded.index_kernel import index_rings
from stochastics.catalog.readers import read_geojson_rings
from stochastics.geometry import Grid, rasterize
from stochastics.geometry.rasterize import _rasterize
from stochastics.geometry.spatial import make_polygon, mask_to_dense

STEP = 1.0 / 120.0
"""The AORC lattice step, in degrees."""


def _coordinates() -> SimpleNamespace:
    """An AORC-like ascending lattice (the latitude and longitude ``prepare_basin`` reads)."""
    latitude = 30.0 + STEP / 2 + STEP * np.arange(240)
    longitude = -98.0 + STEP / 2 + STEP * np.arange(300)
    return SimpleNamespace(latitude=latitude, longitude=longitude)


def _ring(center: tuple[float, float], radius: float, count: int, seed: int, clockwise: bool = False) -> list:
    """Return a closed irregular star-shaped ring around a center, as GeoJSON positions."""
    rng = np.random.default_rng(seed)
    angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, count))
    radii = radius * rng.uniform(0.6, 1.0, count)
    points = [[float(center[0] + r * np.cos(a)), float(center[1] + r * np.sin(a))] for a, r in zip(angles, radii)]
    if clockwise:
        points = points[::-1]
    return points + [points[0]]


def _write(path: Path, polygons: list[list[list]]) -> Path:
    """Write a MultiPolygon GeoJSON file."""
    path.write_text(json.dumps({"type": "MultiPolygon", "coordinates": polygons}), encoding="utf-8")
    return path


def _package_fractions(path: Path, grid, cell_local: bool) -> np.ndarray:
    """Rasterize the same index rings with the package: cell-local (public) or the archive arithmetic."""
    index_grid = Grid(0.0, 0.0, 1.0, 1.0, rows=grid.rows, columns=grid.columns, crs="grid-index")
    polygon = make_polygon(index_rings(read_geojson_rings(path), grid))
    mask = rasterize(polygon, index_grid) if cell_local else _rasterize(polygon, index_grid, cell_local=False)
    return np.asarray(mask_to_dense(mask), dtype=np.float64)


def _check(fractions: np.ndarray, path: Path, grid) -> np.ndarray:
    """Check one fraction grid against both arithmetics; return the cell-local grid."""
    archive = _package_fractions(path, grid, cell_local=False)
    public = _package_fractions(path, grid, cell_local=True)
    assert fractions.shape == archive.shape == public.shape
    assert np.array_equal(np.asarray(fractions).view(np.uint64), archive.view(np.uint64))
    # The covered cells agree except slivers, which one arithmetic keeps at about 1e-12 and the other rounds away.
    differing = (public > 0.0) != (np.asarray(fractions) > 0.0)
    assert float(np.max(np.abs(public[differing]), initial=0.0)) <= 1e-11
    assert float(np.max(np.abs(np.asarray(fractions)[differing]), initial=0.0)) <= 1e-11
    assert float(np.max(np.abs(public - np.asarray(fractions)))) <= 1e-11
    return public


@pytest.mark.parametrize("seed", [3, 17, 2026])
def test_prepared_fractions_match_both_arithmetics(tmp_path: Path, seed: int) -> None:
    center = (-96.75, 31.0)
    outer = _ring(center, 0.6, 180, seed)
    hole = _ring(center, 0.12, 24, seed + 1, clockwise=True)
    island = _ring((-96.0, 31.55), 0.08, 30, seed + 2)
    watershed = _write(tmp_path / "watershed.geojson", [[outer, hole], [island]])
    basin = prepare_basin(watershed, coordinates=_coordinates())
    _check(np.asarray(basin.fractions), watershed, basin.grid)
    assert basin.cell_indices.size > 1000


@pytest.mark.parametrize("seed", [5, 41])
def test_prepared_subbasin_fractions_match_both_arithmetics(tmp_path: Path, seed: int) -> None:
    center = (-96.75, 31.0)
    ring = _ring(center, 0.6, 120, seed)[:-1]
    half = len(ring) // 2
    hub = [center[0], center[1]]
    west = ring[:half + 1] + [hub, ring[0]]
    east = ring[half:] + [ring[0], hub, ring[half]]
    watershed = _write(tmp_path / "watershed.geojson", [[ring + [ring[0]]]])
    parts = {"west": _write(tmp_path / "west.geojson", [[west]]), "east": _write(tmp_path / "east.geojson", [[east]])}
    basin = prepare_basin(watershed, subbasins=parts, coordinates=_coordinates())
    assert list(basin.subbasin_fractions) == ["west", "east"]
    for name, path in parts.items():
        public = _check(np.asarray(basin.subbasin_fractions[name]), path, basin.grid)
        assert np.count_nonzero(public) > 400
