"""Tests for area-fraction kernels computed in grid index coordinates.

The package rasterizes the polygons and searches the placements. These tests compare its kernels with a cover rule
evaluated in NumPy over dense area fractions, show why the fractions are computed in grid index coordinates rather
than in degrees, and exercise the guard against polygon edges that lie on cell edges. The published Duwamish polygons
are committed under ``fixtures/duwamish``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("zstandard")

from stochastics.catalog.readers import read_geojson_rings
from stochastics.gridded.index_kernel import (
    COVER_TOLERANCE,
    INDEX_GRID_CRS,
    UNIT_WEIGHT_GUARD,
    area_fraction_kernel,
    index_rings,
)
from stochastics.gridded.scan_geometry import FractionKernel, GeometryGrid
from stochastics.geometry import Grid, rasterize, valid_placements
from stochastics.geometry.spatial import make_polygon, mask_to_dense

Ring = tuple[np.ndarray, np.ndarray]
Vertices = list[tuple[float, float]]

DUWAMISH = Path(__file__).resolve().parent / "fixtures" / "duwamish"
"""The published Duwamish watershed and transposition-domain polygons (USGS Watershed Boundary Dataset GeoJSON)."""

DYADIC_GRID = GeometryGrid(lat_index0=100, lon_index0=200, rows=20, columns=28, lat_first=40.0625,
                           lon_first=-100.03125, resolution_x=0.0625, resolution_y=0.125)
"""A grid whose origin (-100.0625, 40.0) and resolutions are short binary fractions, so its index map is exact."""

DUWAMISH_GRID = {"lat_index0": 2751, "lon_index0": 706, "lat_first": 42.924082999999996,
                 "lon_first": -124.11690200000476, "resolution_x": 0.008332999999993262,
                 "resolution_y": 0.008332999999999997}
"""Fields of the published Duwamish domain grid other than its shape."""

TRIANGLE: Vertices = [(7.125, 2.375), (11.375, 6.625), (3.625, 8.125)]
"""A watershed in grid index coordinates whose lowest covered cell is not its leftmost one."""

PENTAGON: Vertices = [(1.125, 0.625), (25.375, 1.875), (26.375, 14.125), (13.875, 19.375), (0.875, 12.625)]
"""A transposition domain in grid index coordinates."""

INVALID_CELLS = [(9, 14), (9, 15), (10, 14), (10, 15), (4, 20), (15, 6), (5, 22), (6, 22), (7, 22), (8, 22),
                 (9, 22), (19, 27)]
"""Invalid cells of the dyadic grid: a block, part of a column, single cells, and a cell outside the domain."""


def _degrees(vertices: Vertices, grid: GeometryGrid) -> Ring:
    """Return the longitudes and latitudes of vertices given in grid index coordinates."""
    origin_x, origin_y = grid.index_origin
    u, v = (np.array(values, dtype=np.float64) for values in zip(*vertices))
    return origin_x + u * grid.resolution_x, origin_y + v * grid.resolution_y


def _index_ring(vertices: Vertices) -> Ring:
    """Return vertices given in grid index coordinates as a ring of coordinate arrays."""
    u, v = (np.array(values, dtype=np.float64) for values in zip(*vertices))
    return u, v


def _valid_cells(shape: tuple[int, int], invalid: list[tuple[int, int]]) -> np.ndarray:
    """Return a valid-cell grid in which the listed cells are invalid."""
    valid = np.ones(shape, dtype=bool)
    for row, column in invalid:
        valid[row, column] = False
    return valid


def _unit_fractions(rings: list[Ring], shape: tuple[int, int]) -> np.ndarray:
    """Return the cell-local dense area fractions of rings given in grid index coordinates, on unit cells."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=shape[0], columns=shape[1], crs="unit cells")
    return np.asarray(mask_to_dense(rasterize(make_polygon(rings), grid)), dtype=np.float64)


def _archive_fractions(rings: list[Ring], shape: tuple[int, int]) -> np.ndarray:
    """Return the archive's ``area-fraction`` fractions (contracts §2.6) of index rings, on unit cells.

    The convention is the package's absolute-coordinate shoelace arithmetic (``_rasterize(..., cell_local=False)``),
    not the public rasterizer's, which takes cell-local areas.
    """
    from stochastics.geometry.rasterize import _rasterize

    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=shape[0], columns=shape[1], crs="unit cells")
    polygon = make_polygon(rings)
    return np.asarray(mask_to_dense(_rasterize(polygon, grid, cell_local=False)), dtype=np.float64)


def _brute_force_cover_rule(kernel: np.ndarray, domain: np.ndarray, tolerance: float) -> np.ndarray:
    """Return the placements at which every kernel weight is at most the domain weight below it plus the tolerance."""
    height, width = kernel.shape
    placements = np.zeros((domain.shape[0] - height + 1, domain.shape[1] - width + 1), dtype=bool)
    for row in range(placements.shape[0]):
        for column in range(placements.shape[1]):
            window = domain[row : row + height, column : column + width]
            placements[row, column] = bool(np.all(kernel <= window + tolerance))
    return placements


def _support_rule(kernel: np.ndarray, domain: np.ndarray) -> np.ndarray:
    """Return the placements at which every cell of positive kernel weight lies on a cell of positive domain weight."""
    height, width = kernel.shape
    placements = np.zeros((domain.shape[0] - height + 1, domain.shape[1] - width + 1), dtype=bool)
    for row in range(placements.shape[0]):
        for column in range(placements.shape[1]):
            window = domain[row : row + height, column : column + width]
            placements[row, column] = bool(np.all(window[kernel > 0.0] > 0.0))
    return placements


def _dyadic_kernel(watershed: Vertices | None = None, grid: object = DYADIC_GRID,
                   valid: np.ndarray | None = None) -> FractionKernel:
    """Compute the kernel of a watershed, by default the triangle, in the pentagon domain of the dyadic grid."""
    rings = [] if watershed == [] else [_degrees(TRIANGLE if watershed is None else watershed, DYADIC_GRID)]
    cells = _valid_cells(DYADIC_GRID.shape, INVALID_CELLS) if valid is None else valid
    return area_fraction_kernel(rings, [_degrees(PENTAGON, DYADIC_GRID)], grid, cells)  # type: ignore[arg-type]


def test_constants_follow_the_contract() -> None:
    """The cover rule tolerance, the unit-weight guard, and the index grid token have their documented values."""
    assert (COVER_TOLERANCE, UNIT_WEIGHT_GUARD, INDEX_GRID_CRS) == (1e-12, 1e-10, "grid-index")


def test_index_rings_map_cell_corners_to_integers() -> None:
    """Cell corners map to their integer column and row, as new float64 arrays, ring by ring and in vertex order."""
    corners = (np.array([-100.0625, -98.3125, -98.3125, -100.0625]), np.array([40.0, 40.0, 42.5, 42.5]))
    cell = ([-99.75, -99.6875, -99.6875, -99.75], [40.875, 40.875, 41.0, 41.0])
    mapped = index_rings([corners, cell], DYADIC_GRID)
    assert [(x.tolist(), y.tolist()) for x, y in mapped] == [([0.0, 28.0, 28.0, 0.0], [0.0, 0.0, 20.0, 20.0]),
                                                             ([5.0, 6.0, 6.0, 5.0], [7.0, 7.0, 8.0, 8.0])]
    assert all(x.dtype == y.dtype == np.float64 for x, y in mapped)
    assert not np.shares_memory(mapped[0][0], corners[0]) and not np.shares_memory(mapped[0][1], corners[1])
    assert index_rings([], DYADIC_GRID) == []
    duwamish = GeometryGrid(rows=748, columns=465, **DUWAMISH_GRID)
    origin = index_rings([(np.array([duwamish.index_origin[0]]), np.array([duwamish.index_origin[1]]))], duwamish)
    assert (origin[0][0].tolist(), origin[0][1].tolist()) == ([0.0], [0.0])


GOOD_RING = (np.array([0.0, 1.0, 1.0]), np.array([0.0, 0.0, 1.0]))


@pytest.mark.parametrize(("rings", "grid", "message"), [
    ([GOOD_RING], (20, 28), "GeometryGrid"),
    (None, DYADIC_GRID, "sequence"),
    ([(GOOD_RING[0], GOOD_RING[1], GOOD_RING[1])], DYADIC_GRID, "Ring 0"),
    ([GOOD_RING, (np.zeros((3, 1)), np.zeros(3))], DYADIC_GRID, "Ring 1"),
    ([(np.zeros(3), np.zeros(4))], DYADIC_GRID, "Ring 0"),
    ([(["a", "b", "c"], np.zeros(3))], DYADIC_GRID, "Ring 0"),
    ([(np.array([0.0, np.nan, 1.0]), np.zeros(3))], DYADIC_GRID, "finite"),
    ([(np.zeros(3), np.array([0.0, np.inf, 1.0]))], DYADIC_GRID, "finite"),
], ids=["grid-of-another-type", "no-sequence", "three-arrays", "two-dimensional", "unequal-lengths", "text", "nan",
        "infinity"])
def test_index_rings_reject_malformed_input(rings: object, grid: object, message: str) -> None:
    """Another grid type, rings that are not pairs of numeric one-dimensional arrays, and non-finite values raise."""
    with pytest.raises(ValueError, match=message):
        index_rings(rings, grid)  # type: ignore[arg-type]


def test_interior_weights_are_exactly_one_in_grid_index_coordinates_and_in_degrees() -> None:
    """On the Duwamish grid, grid index coordinates and the package's rasterize in degrees both give interior cells a
    weight of exactly 1.

    The public ``rasterize`` takes each cell's shoelace sum relative to the cell's lower-left corner, so near longitude -124 and latitude 43 an interior cell
    still weighs exactly 1. The placement search in degrees then keeps the same 40 placements that grid index
    coordinates find, the watershed's own position among them.
    """
    from stochastics.geometry import Polygon, Ring

    grid = GeometryGrid(rows=16, columns=24, **DUWAMISH_GRID)
    domain = [_degrees([(3.3, 2.2), (17.6, 2.2), (17.6, 11.7), (3.3, 11.7)], grid)]
    watershed = [_degrees([(5.25, 4.25), (10.75, 4.25), (10.75, 8.75), (5.25, 8.75)], grid)]
    interior = (slice(3, 11), slice(4, 17))
    in_index = _unit_fractions(index_rings(domain, grid), grid.shape)[interior]
    assert in_index.size == 104 and np.all(in_index == 1.0)
    package_grid = Grid(*grid.index_origin, grid.resolution_x, grid.resolution_y, grid.rows, grid.columns,
                        "EPSG:4326")
    package_domain = rasterize(Polygon([Ring(*ring) for ring in domain]), package_grid)
    package_watershed = rasterize(Polygon([Ring(*ring) for ring in watershed]), package_grid)
    assert np.all(package_domain.to_dense().reshape(grid.shape)[interior] == 1.0)
    kernel = area_fraction_kernel(watershed, domain, grid, np.ones(grid.shape, dtype=bool))
    ours = valid_placements(package_watershed, package_domain, 1e-12)
    assert (kernel.n_valid_full, ours.count) == (40, 40)
    offsets = {ours.offset_of(int(i)) for i in ours.placement_indices}
    assert (0, 0) in offsets


def test_placements_equal_a_brute_force_cover_rule() -> None:
    """Weights, window, and placements equal a NumPy cover rule over area fractions, computed without a placement search.

    The dyadic grid maps the degree rings back to the index vertices exactly. The reference fractions come from
    rasterizing the index vertices on unit cells, and a placement is valid when every cropped watershed weight is at
    most the domain weight below it, zero on invalid cells, plus 1e-12.
    """
    watershed, domain = [_index_ring(TRIANGLE)], [_index_ring(PENTAGON)]
    degree_watershed, degree_domain = [_degrees(TRIANGLE, DYADIC_GRID)], [_degrees(PENTAGON, DYADIC_GRID)]
    mapped = index_rings(degree_watershed + degree_domain, DYADIC_GRID)
    assert [(x.tolist(), y.tolist()) for x, y in mapped] == [(x.tolist(), y.tolist()) for x, y in watershed + domain]
    valid = _valid_cells(DYADIC_GRID.shape, INVALID_CELLS)
    fractions = _archive_fractions(watershed, DYADIC_GRID.shape)
    restricted = np.where(valid, _archive_fractions(domain, DYADIC_GRID.shape), 0.0)
    # The cell-local fractions cover the same cells within 1e-12 of a cell.
    local = _unit_fractions(watershed, DYADIC_GRID.shape)
    assert np.array_equal(local > 0.0, fractions > 0.0)
    assert float(np.max(np.abs(local - fractions))) <= 1e-12
    rows, columns = np.nonzero(fractions)
    row0, col0 = int(rows.min()), int(columns.min())
    reference = np.ascontiguousarray(fractions[row0 : int(rows.max()) + 1, col0 : int(columns.max()) + 1])
    expected = _brute_force_cover_rule(reference, restricted, 1e-12)
    assert divmod(int(np.flatnonzero(fractions)[0]), DYADIC_GRID.columns) == (2, 6)

    kernel = area_fraction_kernel(degree_watershed, degree_domain, DYADIC_GRID, valid)

    assert isinstance(kernel, FractionKernel)
    assert (kernel.home, kernel.shape) == ((row0, col0), reference.shape) == ((2, 3), (7, 9))
    assert kernel.weights.tobytes() == reference.tobytes()
    assert kernel.valid_full.shape == expected.shape == (14, 20)
    assert np.array_equal(kernel.valid_full, expected) and kernel.n_valid_full == 94
    assert kernel.weight_sum == float(reference.sum()) == pytest.approx(19.65625, abs=1e-12)
    assert int(_support_rule(reference, restricted).sum()) == 105
    assert int(_brute_force_cover_rule(reference, _archive_fractions(domain, DYADIC_GRID.shape), 1e-12).sum()) == 171


def test_kernel_from_geojson_files_has_a_tight_window_a_valid_home_and_its_weight_sum(tmp_path: Path) -> None:
    """Rings read from GeoJSON files give a kernel whose window, home, weight sum, and placement grid agree."""
    grid = GeometryGrid(rows=40, columns=60, **DUWAMISH_GRID)
    heptagon = [(12.3, 8.2), (19.7, 7.4), (24.6, 11.9), (22.8, 17.3), (17.1, 19.6), (11.4, 16.8), (9.6, 12.7)]
    hexagon = [(2.4, 1.7), (56.3, 3.2), (58.6, 21.4), (47.2, 38.3), (8.8, 37.1), (1.3, 19.9)]
    shed = [[float(x), float(y)] for x, y in zip(*_degrees(heptagon, grid))]
    area = [[float(x), float(y)] for x, y in zip(*_degrees(hexagon, grid))]
    watershed_path, domain_path = tmp_path / "watershed.geojson", tmp_path / "domain.geojson"
    clockwise = (shed + shed[:1])[::-1]
    watershed_path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [clockwise]}}]}),
        encoding="utf-8")
    domain_path.write_text(json.dumps({"type": "MultiPolygon", "coordinates": [[area + area[:1]]]}), encoding="utf-8")
    block = [(row, column) for row in range(25, 28) for column in range(40, 44)]
    valid = _valid_cells(grid.shape, [(3, 30), (33, 12), *block])

    kernel = area_fraction_kernel(read_geojson_rings(watershed_path), read_geojson_rings(domain_path), grid, valid)

    weights = kernel.weights
    assert (kernel.home, kernel.shape) == ((7, 9), (13, 16))
    assert all(np.any(edge > 0.0) for edge in (weights[0], weights[-1], weights[:, 0], weights[:, -1]))
    assert np.all((weights >= 0.0) & (weights <= 1.0)) and np.count_nonzero(weights == 1.0) == 103
    assert kernel.valid_full.shape == (40 - 13 + 1, 60 - 16 + 1) and kernel.valid_full[kernel.home]
    assert kernel.n_valid_full == 704
    assert kernel.weight_sum == float(weights.sum()) == pytest.approx(128.515, rel=1e-12)


def test_guard_rejects_a_watershed_edge_on_a_cell_edge() -> None:
    """A watershed edge on a row line in degrees maps just inside the row, and the weights just below 1 raise.

    On the Duwamish grid the row line ``origin_y + 3 * resolution_y`` maps to 3.0000000000001337 in grid index
    coordinates, so the watershed misses about 1.3e-13 of each cell of row 3 that it spans.
    """
    grid = GeometryGrid(rows=16, columns=24, **DUWAMISH_GRID)
    origin_x, origin_y = grid.index_origin
    left, right = origin_x + 5.3 * grid.resolution_x, origin_x + 11.6 * grid.resolution_x
    bottom, top = origin_y + 3 * grid.resolution_y, origin_y + 8.4 * grid.resolution_y
    watershed = [(np.array([left, right, right, left]), np.array([bottom, bottom, top, top]))]
    domain = [_degrees([(1.3, 0.4), (22.6, 0.4), (22.6, 14.7), (1.3, 14.7)], grid)]
    mapped = index_rings(watershed, grid)
    assert mapped[0][1][0] == 3.0000000000001337
    row3 = _unit_fractions(mapped, grid.shape)[3, 6:11]
    assert np.all((row3 < 1.0) & (row3 > 1.0 - UNIT_WEIGHT_GUARD))
    with pytest.raises(ValueError, match="watershed weight"):
        area_fraction_kernel(watershed, domain, grid, np.ones(grid.shape, dtype=bool))


def test_guard_rejects_a_restricted_domain_edge_on_a_cell_edge() -> None:
    """A domain edge on a row line raises unless the cells it cuts are invalid, which removes their weights."""
    grid = GeometryGrid(rows=16, columns=24, **DUWAMISH_GRID)
    origin_x, origin_y = grid.index_origin
    watershed = [_degrees([(5.3, 4.4), (11.6, 4.4), (11.6, 8.4), (5.3, 8.4)], grid)]
    left, right = origin_x + 1.3 * grid.resolution_x, origin_x + 22.6 * grid.resolution_x
    bottom, top = origin_y + 0.4 * grid.resolution_y, origin_y + 10 * grid.resolution_y
    domain = [(np.array([left, right, right, left]), np.array([bottom, bottom, top, top]))]
    assert index_rings(domain, grid)[0][1][2] == 9.999999999999593
    valid = np.ones(grid.shape, dtype=bool)
    with pytest.raises(ValueError, match="restricted domain weight"):
        area_fraction_kernel(watershed, domain, grid, valid)
    valid[9, :] = False
    kernel = area_fraction_kernel(watershed, domain, grid, valid)
    assert kernel.home == (4, 5) and kernel.valid_full[kernel.home]


UNUSABLE_INPUTS: list[tuple[str, Callable[[], FractionKernel], str]] = [
    ("grid-of-another-type", lambda: _dyadic_kernel(grid=(20, 28)), "GeometryGrid"),
    ("integer-valid-cells", lambda: _dyadic_kernel(valid=np.ones((20, 28), dtype=np.uint8)), "valid_cells"),
    ("valid-cells-of-another-shape", lambda: _dyadic_kernel(valid=np.ones((20, 27), dtype=bool)), "valid_cells"),
    ("no-watershed-rings", lambda: _dyadic_kernel(watershed=[]), "covers no cell"),
    ("watershed-beyond-the-grid", lambda: _dyadic_kernel(watershed=[(30.5, 2.5), (33.5, 2.5), (31.5, 5.5)]),
     "covers no cell"),
    ("clockwise-watershed", lambda: _dyadic_kernel(watershed=TRIANGLE[::-1]), "covers no cell"),
    ("watershed-on-an-invalid-cell", lambda: _dyadic_kernel(valid=_valid_cells((20, 28), [*INVALID_CELLS, (5, 7)])),
     "not a valid placement"),
    ("watershed-crossing-the-domain-edge",
     lambda: _dyadic_kernel(watershed=[(0.375, 5.625), (8.125, 7.375), (2.625, 11.125)]), "not a valid placement"),
]


@pytest.mark.parametrize(("build", "message"), [(build, message) for _, build, message in UNUSABLE_INPUTS],
                         ids=[name for name, _, _ in UNUSABLE_INPUTS])
def test_area_fraction_kernel_rejects_unusable_inputs(build: Callable[[], FractionKernel], message: str) -> None:
    """Another grid type, malformed valid cells, a watershed that covers no cell, and an invalid home raise."""
    with pytest.raises(ValueError, match=message):
        build()


def test_module_import_and_ring_mapping_do_not_start_the_runtime() -> None:
    """A fresh interpreter imports the module and maps rings, after which pythonnet reports no runtime."""
    program = (
        "import sys\n"
        "import numpy as np\n"
        "import pythonnet\n"
        "from stochastics.gridded.index_kernel import index_rings\n"
        "from stochastics.gridded.scan_geometry import GeometryGrid\n"
        "grid = GeometryGrid(0, 0, 20, 28, 40.0625, -100.03125, 0.0625, 0.125)\n"
        "x, y = index_rings([(np.array([-100.0625, -98.3125]), np.array([40.0, 42.5]))], grid)[0]\n"
        "print(x.tolist(), y.tolist(), 'clr' in sys.modules, pythonnet.get_runtime_info() is None)\n"
    )
    completed = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "[0.0, 28.0] [0.0, 20.0] False True"


def test_published_duwamish_inputs_give_the_documented_area_fraction_kernel() -> None:
    """The published Duwamish GeoJSON files on the Duwamish domain grid give its area-fraction kernel.

    Every cell counts as valid here, so the placement count reflects the domain polygon alone. The kernel window
    equals the stormhub-binary window of the published scans.
    """
    basin = DUWAMISH
    grid = GeometryGrid(rows=748, columns=465, **DUWAMISH_GRID)
    kernel = area_fraction_kernel(read_geojson_rings(basin / "watershed-boundary.geojson"),
                                      read_geojson_rings(basin / "transposition-domain.geojson"), grid,
                                      np.ones(grid.shape, dtype=bool))
    assert (kernel.home, kernel.shape) == ((503, 211), (56, 128))
    assert int(np.count_nonzero(kernel.weights)) == 2397 and int(np.count_nonzero(kernel.weights == 1.0)) == 1911
    assert repr(kernel.weight_sum) == "2154.1796090240823"
    assert kernel.n_valid_full == 90838
