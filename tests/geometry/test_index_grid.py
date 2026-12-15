"""Grid-index kernels: ring mapping, the fractional watershed kernel, its placements, and the guards.

The kernels are computed by the package's rasterizer and placement search, so the brute-force
NumPy cover rule and the pinned Duwamish-grid values are checked without .NET.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from stochastics.geometry import (
    COVER_TOLERANCE,
    INDEX_GRID_CRS,
    UNIT_WEIGHT_GUARD,
    FractionalKernel,
    Grid,
    Polygon,
    fractional_kernel,
    index_rings,
    rasterize,
    valid_placements,
)
from stochastics.geometry.rasterize import _rasterize

Ring = tuple[np.ndarray, np.ndarray]
Vertices = list[tuple[float, float]]


def aorc_grid(rows: int, columns: int, lat_first: float, lon_first: float, resolution_x: float,
              resolution_y: float) -> Grid:
    """A domain grid from its first-cell center and resolutions, as the AORC scan geometry declares it."""
    return Grid(lon_first - resolution_x / 2, lat_first - resolution_y / 2, resolution_x, resolution_y,
                rows=rows, columns=columns, crs="EPSG:4326")


DYADIC_GRID = aorc_grid(20, 28, lat_first=40.0625, lon_first=-100.03125, resolution_x=0.0625, resolution_y=0.125)
"""A grid whose origin (-100.0625, 40.0) and resolutions are short binary fractions, so its index map is exact."""

DUWAMISH = {"lat_first": 42.924082999999996, "lon_first": -124.11690200000476,
            "resolution_x": 0.008332999999993262, "resolution_y": 0.008332999999999997}
"""The published Duwamish domain grid's first-cell center and resolutions."""

TRIANGLE: Vertices = [(7.125, 2.375), (11.375, 6.625), (3.625, 8.125)]
"""A watershed in grid index coordinates whose lowest covered cell is not its leftmost one."""

PENTAGON: Vertices = [(1.125, 0.625), (25.375, 1.875), (26.375, 14.125), (13.875, 19.375), (0.875, 12.625)]
"""A transposition domain in grid index coordinates."""

INVALID_CELLS = [(9, 14), (9, 15), (10, 14), (10, 15), (4, 20), (15, 6), (5, 22), (6, 22), (7, 22), (8, 22),
                 (9, 22), (19, 27)]
"""Invalid cells of the dyadic grid: a block, part of a column, single cells, and a cell outside the domain."""


def _degrees(vertices: Vertices, grid: Grid) -> Ring:
    """Return the longitudes and latitudes of vertices given in grid index coordinates."""
    u, v = (np.array(values, dtype=np.float64) for values in zip(*vertices, strict=True))
    return grid.origin_x + u * grid.cell_width, grid.origin_y + v * grid.cell_height


def _index_ring(vertices: Vertices) -> Ring:
    """Return vertices given in grid index coordinates as a ring of coordinate arrays."""
    u, v = (np.array(values, dtype=np.float64) for values in zip(*vertices, strict=True))
    return u, v


def _valid_cells(shape: tuple[int, int], invalid: list[tuple[int, int]]) -> np.ndarray:
    """Return a valid-cell grid in which the listed cells are invalid."""
    valid = np.ones(shape, dtype=bool)
    for row, column in invalid:
        valid[row, column] = False
    return valid


def _unit_fractions(rings: list[Ring], shape: tuple[int, int]) -> np.ndarray:
    """Return the dense area fractions of rings given in grid index coordinates, on unit cells.

    The area-fraction convention's arithmetic (the reference rasterizer, ``cell_local=False``).
    """
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=shape[0], columns=shape[1], crs="unit cells")
    return _rasterize(Polygon.from_coordinates([list(map(list, zip(x, y, strict=True))) for x, y in rings]),
                      grid, cell_local=False).to_dense_grid()


def _brute_force_cover_rule(kernel: np.ndarray, domain: np.ndarray, tolerance: float) -> np.ndarray:
    """Return the placements at which every kernel weight is at most the domain weight below it plus the tolerance."""
    height, width = kernel.shape
    placements = np.zeros((domain.shape[0] - height + 1, domain.shape[1] - width + 1), dtype=bool)
    for row in range(placements.shape[0]):
        for column in range(placements.shape[1]):
            window = domain[row:row + height, column:column + width]
            placements[row, column] = bool(np.all(kernel <= window + tolerance))
    return placements


def _support_rule(kernel: np.ndarray, domain: np.ndarray) -> np.ndarray:
    """Return the placements at which every cell of positive kernel weight lies on a cell of positive domain weight."""
    height, width = kernel.shape
    placements = np.zeros((domain.shape[0] - height + 1, domain.shape[1] - width + 1), dtype=bool)
    for row in range(placements.shape[0]):
        for column in range(placements.shape[1]):
            window = domain[row:row + height, column:column + width]
            placements[row, column] = bool(np.all(window[kernel > 0.0] > 0.0))
    return placements


def _dyadic_kernel(watershed: Vertices | None = None, grid: object = DYADIC_GRID,
                   valid: np.ndarray | None = None) -> FractionalKernel:
    """Compute the kernel of a watershed, by default the triangle, in the pentagon domain of the dyadic grid."""
    rings = [] if watershed == [] else [_degrees(TRIANGLE if watershed is None else watershed, DYADIC_GRID)]
    cells = _valid_cells(DYADIC_GRID.shape, INVALID_CELLS) if valid is None else valid
    return fractional_kernel(rings, [_degrees(PENTAGON, DYADIC_GRID)], grid, cells)  # type: ignore[arg-type]


def test_constants_follow_the_contract() -> None:
    assert (COVER_TOLERANCE, UNIT_WEIGHT_GUARD, INDEX_GRID_CRS) == (1e-12, 1e-10, "grid-index")


def test_index_rings_map_cell_corners_to_integers() -> None:
    corners = (np.array([-100.0625, -98.3125, -98.3125, -100.0625]), np.array([40.0, 40.0, 42.5, 42.5]))
    cell = ([-99.75, -99.6875, -99.6875, -99.75], [40.875, 40.875, 41.0, 41.0])
    mapped = index_rings([corners, cell], DYADIC_GRID)
    assert [(x.tolist(), y.tolist()) for x, y in mapped] == [([0.0, 28.0, 28.0, 0.0], [0.0, 0.0, 20.0, 20.0]),
                                                             ([5.0, 6.0, 6.0, 5.0], [7.0, 7.0, 8.0, 8.0])]
    assert all(x.dtype == y.dtype == np.float64 for x, y in mapped)
    assert not np.shares_memory(mapped[0][0], corners[0]) and not np.shares_memory(mapped[0][1], corners[1])
    assert index_rings([], DYADIC_GRID) == []
    duwamish = aorc_grid(748, 465, **DUWAMISH)
    origin = index_rings([(np.array([duwamish.origin_x]), np.array([duwamish.origin_y]))], duwamish)
    assert (origin[0][0].tolist(), origin[0][1].tolist()) == ([0.0], [0.0])


GOOD_RING = (np.array([0.0, 1.0, 1.0]), np.array([0.0, 0.0, 1.0]))


@pytest.mark.parametrize(("rings", "grid", "message"), [
    ([GOOD_RING], (20, 28), "Grid"),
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
    with pytest.raises(ValueError, match=message):
        index_rings(rings, grid)  # type: ignore[arg-type]


def test_interior_weights_are_exactly_one_in_grid_index_coordinates_and_in_degrees() -> None:
    """On the Duwamish grid, interior cells weigh exactly 1 both in grid index coordinates and in degrees.

    The rasterizer takes each cell's shoelace area relative to the cell's corner, so the magnitude of
    longitude -124 and latitude 43 does not leak into the weights, and the cover rule at 1e-12 places the
    watershed 40 ways on either grid.
    """
    grid = aorc_grid(16, 24, **DUWAMISH)
    domain = [_degrees([(3.3, 2.2), (17.6, 2.2), (17.6, 11.7), (3.3, 11.7)], grid)]
    watershed = [_degrees([(5.25, 4.25), (10.75, 4.25), (10.75, 8.75), (5.25, 8.75)], grid)]
    interior = (slice(3, 11), slice(4, 17))
    in_index = _unit_fractions(index_rings(domain, grid), grid.shape)[interior]
    domain_in_degrees = rasterize(Polygon.from_coordinates([list(map(list, zip(*domain[0], strict=True)))]), grid)
    in_degrees = domain_in_degrees.to_dense_grid()[interior]
    assert in_index.size == 104 and np.all(in_index == 1.0)
    assert np.all(in_degrees == 1.0)
    kernel = fractional_kernel(watershed, domain, grid, np.ones(grid.shape, dtype=bool))
    assert kernel.n_valid_full == 40
    watershed_in_degrees = rasterize(Polygon.from_coordinates([list(map(list, zip(*watershed[0], strict=True)))]),
                                     grid)
    assert valid_placements(watershed_in_degrees, domain_in_degrees, COVER_TOLERANCE).count == 40


def test_placements_equal_a_brute_force_cover_rule() -> None:
    watershed, domain = [_index_ring(TRIANGLE)], [_index_ring(PENTAGON)]
    degree_watershed, degree_domain = [_degrees(TRIANGLE, DYADIC_GRID)], [_degrees(PENTAGON, DYADIC_GRID)]
    mapped = index_rings(degree_watershed + degree_domain, DYADIC_GRID)
    assert [(x.tolist(), y.tolist()) for x, y in mapped] == [(x.tolist(), y.tolist()) for x, y in watershed + domain]
    valid = _valid_cells(DYADIC_GRID.shape, INVALID_CELLS)
    fractions = _unit_fractions(watershed, DYADIC_GRID.shape)
    restricted = np.where(valid, _unit_fractions(domain, DYADIC_GRID.shape), 0.0)
    rows, columns = np.nonzero(fractions)
    row0, col0 = int(rows.min()), int(columns.min())
    reference = np.ascontiguousarray(fractions[row0:int(rows.max()) + 1, col0:int(columns.max()) + 1])
    expected = _brute_force_cover_rule(reference, restricted, 1e-12)
    assert divmod(int(np.flatnonzero(fractions)[0]), DYADIC_GRID.columns) == (2, 6)

    kernel = fractional_kernel(degree_watershed, degree_domain, DYADIC_GRID, valid)

    assert isinstance(kernel, FractionalKernel)
    assert (kernel.home, kernel.shape) == ((row0, col0), reference.shape) == ((2, 3), (7, 9))
    assert kernel.weights.tobytes() == reference.tobytes()
    assert kernel.valid_full.shape == expected.shape == (14, 20)
    assert np.array_equal(kernel.valid_full, expected) and kernel.n_valid_full == 94
    assert kernel.weight_sum == float(reference.sum()) == pytest.approx(19.65625, abs=1e-12)
    assert int(_support_rule(reference, restricted).sum()) == 105
    assert int(_brute_force_cover_rule(reference, _unit_fractions(domain, DYADIC_GRID.shape), 1e-12).sum()) == 171


def test_kernel_arrays_are_read_only_and_validated() -> None:
    kernel = _dyadic_kernel()
    assert not kernel.weights.flags.writeable and not kernel.valid_full.flags.writeable
    assert kernel.valid_full[kernel.home]
    with pytest.raises(ValueError, match="weight_sum"):
        FractionalKernel(kernel.weights, kernel.row0, kernel.col0, kernel.weight_sum + 1.0, kernel.valid_full)
    with pytest.raises(ValueError, match="positive"):
        FractionalKernel(np.zeros((2, 2)), 0, 0, 0.0, np.ones((1, 1), dtype=bool))
    with pytest.raises(ValueError, match="finite"):
        FractionalKernel(np.array([[np.nan, 1.0]]), 0, 0, 1.0, np.ones((1, 1), dtype=bool))
    with pytest.raises(ValueError, match="row0"):
        FractionalKernel(np.ones((1, 1)), -1, 0, 1.0, np.ones((1, 1), dtype=bool))
    with pytest.raises(ValueError, match="valid_full"):
        FractionalKernel(np.ones((1, 1)), 0, 0, 1.0, np.ones((1, 1), dtype=np.uint8))


def test_guard_rejects_a_watershed_edge_on_a_cell_edge() -> None:
    """A watershed edge on a row line in degrees maps just inside the row, and the weights just below 1 raise.

    On the Duwamish grid the row line ``origin_y + 3 * resolution_y`` maps to 3.0000000000001337 in grid index
    coordinates, so the watershed misses about 1.3e-13 of each cell of row 3 that it spans.
    """
    grid = aorc_grid(16, 24, **DUWAMISH)
    left, right = grid.origin_x + 5.3 * grid.cell_width, grid.origin_x + 11.6 * grid.cell_width
    bottom, top = grid.origin_y + 3 * grid.cell_height, grid.origin_y + 8.4 * grid.cell_height
    watershed = [(np.array([left, right, right, left]), np.array([bottom, bottom, top, top]))]
    domain = [_degrees([(1.3, 0.4), (22.6, 0.4), (22.6, 14.7), (1.3, 14.7)], grid)]
    mapped = index_rings(watershed, grid)
    assert mapped[0][1][0] == 3.0000000000001337
    row3 = _unit_fractions(mapped, grid.shape)[3, 6:11]
    assert np.all((row3 < 1.0) & (row3 > 1.0 - UNIT_WEIGHT_GUARD))
    with pytest.raises(ValueError, match="watershed weight"):
        fractional_kernel(watershed, domain, grid, np.ones(grid.shape, dtype=bool))


def test_guard_rejects_a_restricted_domain_edge_on_a_cell_edge() -> None:
    grid = aorc_grid(16, 24, **DUWAMISH)
    watershed = [_degrees([(5.3, 4.4), (11.6, 4.4), (11.6, 8.4), (5.3, 8.4)], grid)]
    left, right = grid.origin_x + 1.3 * grid.cell_width, grid.origin_x + 22.6 * grid.cell_width
    bottom, top = grid.origin_y + 0.4 * grid.cell_height, grid.origin_y + 10 * grid.cell_height
    domain = [(np.array([left, right, right, left]), np.array([bottom, bottom, top, top]))]
    assert index_rings(domain, grid)[0][1][2] == 9.999999999999593
    valid = np.ones(grid.shape, dtype=bool)
    with pytest.raises(ValueError, match="restricted domain weight"):
        fractional_kernel(watershed, domain, grid, valid)
    valid[9, :] = False
    kernel = fractional_kernel(watershed, domain, grid, valid)
    assert kernel.home == (4, 5) and kernel.valid_full[kernel.home]


UNUSABLE_INPUTS: list[tuple[str, Callable[[], FractionalKernel], str]] = [
    ("grid-of-another-type", lambda: _dyadic_kernel(grid=(20, 28)), "Grid"),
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
def test_fractional_kernel_rejects_unusable_inputs(build: Callable[[], FractionalKernel], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build()
