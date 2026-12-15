"""Placement layouts against a barrier: spill shares, the region within a hard barrier and the placement export.

A placement moves the basin's cell-weight mask by a whole number of cells. A barrier of published units (``barrier``)
divides the grid into the basin's side and the side across it. Each placement's *spill share* is
the share of the mask's weight that lands on the across side: the mask's weights times each cell's uncovered fraction of
the barrier, summed and divided by the mask's total weight, for every shift at once by one slice window per mask cell
(``layout``). A basin whose own divide is the barrier's moves along it with a small share, so a placement is within
the barrier when its share is at most ``INSIDE_SHARE`` and it is 8-connected to the basin's own placement through such
placements (``presumed_alike``); against a hard barrier the placements further across never join a domain. The share
bounds how much cross-barrier rain a transposed storm may mix into the basin average: at a tenth, a 50 % difference
across the divide moves a basin estimate by at most about 5 %.

The basin's own placement (the zero shift) is always in, whatever its share, so a domain always contains the basin.
The product handed to a catalog is the set of placements, exported as a ``ValidPlacementRegion`` built from their
indices (``placement_region``), never re-derived from a polygon, which would re-admit shifts the share rule left out.

References: Schreiner, L.C., Riedel, J.T. (1978), Probable Maximum Precipitation Estimates, United States East of
the 105th Meridian, Hydrometeorological Report No. 51, National Oceanic and Atmospheric Administration (section
2.4.2(a), the Appalachian ridge); Corrigan, P., Fenn, D.D., Kluck, D.R., Vogel, J.L. (1999), Probable Maximum
Precipitation for California, Hydrometeorological Report No. 59 (section 9.6, the general transposition limits).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stochastics.geometry.grid import Grid
from stochastics.geometry.mask import CellWeightMask
from stochastics.geometry.placements import ValidPlacementRegion, watershed_anchor
from stochastics.geometry.polygon import Polygon
from stochastics.geometry.rasterize import rasterize

__all__ = ["INSIDE_SHARE", "Layout", "connected", "covered_cells", "geodesic_km", "lattice", "lattice_step", "layout",
           "outside_coverage", "placement_region", "presumed_alike", "reference_disc", "respill", "sector_of", "spill_report", "touches",
           "union_polygon"]

INSIDE_SHARE = 0.10
"""The largest spill share of a placement presumed alike with the basin."""


SHARE_TOLERANCE = 1e-12
"""Rounding allowed when a share is compared with a limit (a tenth of a mask's weight is not exact in binary)."""


def outside_coverage(barrier: Polygon, grid: Grid) -> np.ndarray:
    """Return each cell's fraction outside a barrier.

    Parameters
    ----------
    barrier : Polygon
        The permitted region, in the grid's coordinates (``barrier.permitted_polygon`` of buffered units).
    grid : Grid
        The search grid.

    Returns
    -------
    numpy.ndarray
        ``grid.shape`` fractions in [0, 1], row 0 at the bottom: 1 minus the barrier's exact covered fraction.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=3, crs="T")
    >>> outside_coverage(Polygon.from_arrays([0.0, 1.5, 1.5, 0.0], [0.0, 0.0, 1.0, 1.0]), grid).tolist()
    [[0.0, 0.5, 1.0]]
    """
    covered = rasterize(barrier, grid).to_dense_grid()
    return np.clip(1.0 - covered, 0.0, 1.0)


@dataclass(frozen=True)
class Layout:
    """Every placement of a basin's mask on a search grid, with its spill share.

    Instances are built by ``layout``.

    Parameters
    ----------
    grid : Grid
        The search grid, row 0 at the bottom.
    mask : CellWeightMask
        The basin's mask on the grid; the zero shift is the basin's own placement.
    row_shift : numpy.ndarray
        Each placement's row shift, ``int64``, ordered by row shift then column shift.
    column_shift : numpy.ndarray
        Each placement's column shift, parallel to ``row_shift``.
    home : int
        The index of the basin's own placement.
    spill : numpy.ndarray
        Each placement's share of the mask's weight outside the barrier.
    """

    grid: Grid
    mask: CellWeightMask
    row_shift: np.ndarray
    column_shift: np.ndarray
    home: int
    spill: np.ndarray
    _lookup: np.ndarray = field(init=False, repr=False, compare=False)
    _first: tuple[int, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Build the raster of shifts that ``index_of`` and ``dense`` read."""
        rows = np.asarray(self.row_shift, dtype=np.int64)
        columns = np.asarray(self.column_shift, dtype=np.int64)
        first = (int(rows.min()), int(columns.min()))
        lookup = np.full((int(rows.max()) - first[0] + 1, int(columns.max()) - first[1] + 1), -1, dtype=np.int64)
        lookup[rows - first[0], columns - first[1]] = np.arange(rows.size, dtype=np.int64)
        lookup.flags.writeable = False
        object.__setattr__(self, "_lookup", lookup)
        object.__setattr__(self, "_first", first)

    @property
    def count(self) -> int:
        """The number of placements."""
        return int(self.row_shift.size)

    @property
    def cell_km(self) -> float:
        """The grid's cell width in kilometres (the CRS unit being the metre)."""
        return float(self.grid.cell_width) / 1000.0

    def index_of(self, row_shift: int, column_shift: int) -> int:
        """Return the index of the placement with the given shift.

        Parameters
        ----------
        row_shift : int
            The placement's row shift.
        column_shift : int
            The placement's column shift.

        Returns
        -------
        int
            The placement's index, or -1 when the shift is not a placement.
        """
        i = int(row_shift) - self._first[0]
        j = int(column_shift) - self._first[1]
        if 0 <= i < self._lookup.shape[0] and 0 <= j < self._lookup.shape[1]:
            return int(self._lookup[i, j])
        return -1

    def dense(self, values: np.ndarray, fill: object = 0) -> np.ndarray:
        """Spread per-placement values onto the raster of shifts.

        Parameters
        ----------
        values : numpy.ndarray
            One value per placement.
        fill : object, default 0
            The value of shifts that are not placements.

        Returns
        -------
        numpy.ndarray
            ``(row shifts, column shifts)`` raster, the first row and column at the smallest shifts.
        """
        values = np.asarray(values)
        out = np.full(self._lookup.shape, fill, dtype=values.dtype)
        on = self._lookup >= 0
        out[on] = values[self._lookup[on]]
        return out


def layout(mask: CellWeightMask, outside: np.ndarray, valid: np.ndarray | None = None) -> Layout:
    """Return every placement of a mask on its grid, with its spill share.

    A placement is a shift that keeps every covered cell of the mask on the grid and, given ``valid``, on valid cells.
    Its spill share is the sum of the mask's weights times ``outside`` at the cells they land on, over the mask's total
    weight, computed for every shift at once by one slice window per mask cell.

    Parameters
    ----------
    mask : CellWeightMask
        The basin's cell-weight mask on the search grid.
    outside : numpy.ndarray
        ``grid.shape`` fractions outside the barrier (``outside_coverage``).
    valid : numpy.ndarray, optional
        ``grid.shape`` booleans, True where the gridded record holds data; a shift landing any covered cell on an
        invalid cell is not a placement. Default every cell valid.

    Returns
    -------
    Layout
        The placements, ordered by row shift then column shift.

    Raises
    ------
    TypeError
        If ``mask`` is not a ``CellWeightMask``.
    ValueError
        If the mask is empty, ``outside`` or ``valid`` does not have the grid's shape, or the basin's own placement
        lands on invalid data.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=4, crs="T")
    >>> lay = layout(CellWeightMask(grid, [1], [1.0], 1.0), np.array([[0.0, 0.0, 0.5, 1.0]]))
    >>> lay.column_shift.tolist(), lay.spill.tolist()
    ([-1, 0, 1, 2], [0.0, 0.0, 0.5, 1.0])
    """
    if not isinstance(mask, CellWeightMask):
        raise TypeError(f"mask must be a CellWeightMask; got {type(mask).__name__}.")
    if mask.count == 0:
        raise ValueError("The mask covers no cell.")
    grid = mask.grid
    outside = np.asarray(outside, dtype=np.float64)
    if outside.shape != grid.shape:
        raise ValueError(f"outside must have the grid's shape {grid.shape}; got {outside.shape}.")
    flags = None
    if valid is not None:
        flags = np.asarray(valid, dtype=bool)
        if flags.shape != grid.shape:
            raise ValueError(f"valid must have the grid's shape {grid.shape}; got {flags.shape}.")
    rows_of, columns_of = np.divmod(mask.cell_indices, grid.columns)
    min_row, max_row = int(rows_of.min()), int(rows_of.max())
    min_column, max_column = int(columns_of.min()), int(columns_of.max())
    shift_rows = grid.rows - (max_row - min_row)
    shift_columns = grid.columns - (max_column - min_column)
    across = np.zeros((shift_rows, shift_columns), dtype=np.float64)
    ok = np.ones((shift_rows, shift_columns), dtype=bool)
    for weight, row, column in zip(mask.weights, rows_of, columns_of, strict=True):
        r, c = int(row) - min_row, int(column) - min_column
        across += weight * outside[r:r + shift_rows, c:c + shift_columns]
        if flags is not None:
            ok &= flags[r:r + shift_rows, c:c + shift_columns]
    i, j = np.nonzero(ok)
    row_shift = (i - min_row).astype(np.int64)
    column_shift = (j - min_column).astype(np.int64)
    at_home = np.flatnonzero((row_shift == 0) & (column_shift == 0))
    if at_home.size == 0:
        raise ValueError("The basin's own placement lands on invalid data.")
    spill = across[i, j] / float(mask.weights.sum())
    for array in (row_shift, column_shift, spill):
        array.flags.writeable = False
    return Layout(grid, mask, row_shift, column_shift, int(at_home[0]), spill)


def respill(layout: Layout, outside: np.ndarray) -> Layout:
    """Return the same placements with their spill shares against another outside raster (a planted barrier).

    Parameters
    ----------
    layout : Layout
        The placements.
    outside : numpy.ndarray
        ``grid.shape`` fractions outside the other barrier.

    Returns
    -------
    Layout
        The same grid, mask, shifts and home with the new shares.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=4, crs="T")
    >>> lay = layout(CellWeightMask(grid, [1], [1.0], 1.0), np.zeros((1, 4)))
    >>> respill(lay, np.array([[0.0, 0.0, 0.0, 1.0]])).spill.tolist()
    [0.0, 0.0, 0.0, 1.0]
    """
    mask, grid = layout.mask, layout.grid
    outside = np.asarray(outside, dtype=np.float64)
    if outside.shape != grid.shape:
        raise ValueError(f"outside must have the grid's shape {grid.shape}; got {outside.shape}.")
    rows_of, columns_of = np.divmod(mask.cell_indices, grid.columns)
    height, width = layout._lookup.shape
    across = np.zeros((height, width), dtype=np.float64)
    for weight, row, column in zip(mask.weights, rows_of, columns_of, strict=True):
        r, c = int(row) + layout._first[0], int(column) + layout._first[1]
        across += weight * outside[r:r + height, c:c + width]
    spill = across[layout.row_shift - layout._first[0], layout.column_shift - layout._first[1]] / float(mask.weights.sum())
    spill.flags.writeable = False
    return Layout(grid, mask, layout.row_shift, layout.column_shift, layout.home, spill)


def lattice_step(lattice_km: float, cell_km: float) -> int:
    """Return the lattice step in cells: the statistics' site spacing over the grid's cell size, a whole number.

    Parameters
    ----------
    lattice_km : float
        The site spacing, in kilometres (``stochastics.domain.grow.build.Settings.lattice_km``).
    cell_km : float
        The grid's cell size, in kilometres.

    Returns
    -------
    int
        The step, at least 1.

    Raises
    ------
    ValueError
        If either is not positive, or the spacing is not a whole number of cells.

    Examples
    --------
    >>> lattice_step(8.0, 4.0)
    2
    """
    if not (float(lattice_km) > 0 and float(cell_km) > 0):
        raise ValueError(f"lattice_km and cell_km must be positive; got {lattice_km!r} and {cell_km!r}.")
    ratio = float(lattice_km) / float(cell_km)
    step = int(round(ratio))
    if step < 1 or abs(ratio - step) > 1e-6 * max(1.0, ratio):
        raise ValueError(f"A {lattice_km:g} km lattice is not a whole number of {cell_km:g} km cells.")
    return step


def lattice(layout: Layout, step: int) -> np.ndarray:
    """Return the placements on a lattice of ``step`` cells anchored at the basin's own placement: the statistics' sites.

    This is the one lattice of the package: the sites a GROW build reads are these placements, and
    ``stochastics.domain.grow.build.prepare`` refuses tables on any other.

    Parameters
    ----------
    layout : Layout
        The placements.
    step : int
        The lattice step in cells (``lattice_step``).

    Returns
    -------
    numpy.ndarray
        The lattice placements' indices, in layout order.

    Raises
    ------
    ValueError
        If ``step`` is not a positive whole number.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=5, crs="T")
    >>> lay = layout(CellWeightMask(grid, [2], [1.0], 1.0), np.zeros((1, 5)))
    >>> lattice(lay, 2).tolist()
    [0, 2, 4]
    """
    if isinstance(step, bool) or int(step) != step or int(step) < 1:
        raise ValueError(f"step must be a positive whole number of cells; got {step!r}.")
    step = int(step)
    dr = layout.row_shift - layout.row_shift[layout.home]
    dc = layout.column_shift - layout.column_shift[layout.home]
    return np.flatnonzero((dr % step == 0) & (dc % step == 0))


def presumed_alike(layout: Layout, share: float = INSIDE_SHARE) -> np.ndarray:
    """Return the placements presumed alike with the basin.

    A placement is admitted when its spill share is at most ``share``; the presumed-alike region is the set of admitted
    placements 8-connected to the basin's own placement by one-cell steps. The basin's own placement is always in.

    Parameters
    ----------
    layout : Layout
        The placements.
    share : float, default INSIDE_SHARE
        The largest spill share admitted.

    Returns
    -------
    numpy.ndarray
        Booleans, one per placement.

    Raises
    ------
    ValueError
        If ``share`` is not in [0, 1].

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=4, crs="T")
    >>> lay = layout(CellWeightMask(grid, [1], [1.0], 1.0), np.array([[0.0, 0.0, 0.5, 0.0]]))
    >>> presumed_alike(lay).tolist()
    [True, True, False, False]
    """
    limit = float(share)
    if not (math.isfinite(limit) and 0.0 <= limit <= 1.0):
        raise ValueError(f"share must lie in [0, 1]; got {share!r}.")
    return connected(layout, layout.spill <= limit + SHARE_TOLERANCE)


def connected(layout: Layout, keep: np.ndarray) -> np.ndarray:
    """Return the kept placements 8-connected to the basin's own placement by one-cell steps; home is always in.

    Parameters
    ----------
    layout : Layout
        The placements.
    keep : numpy.ndarray
        Booleans, one per placement.

    Returns
    -------
    numpy.ndarray
        Booleans: the component of ``keep`` (with home) that holds home.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=4, crs="T")
    >>> lay = layout(CellWeightMask(grid, [1], [1.0], 1.0), np.zeros((1, 4)))
    >>> connected(lay, np.array([True, False, False, True])).tolist()
    [True, True, False, False]
    """
    from scipy import ndimage

    admitted = np.array(keep, dtype=bool, copy=True)
    admitted[layout.home] = True
    labels, _ = ndimage.label(layout.dense(admitted, False), structure=np.ones((3, 3), dtype=bool))
    home_label = labels[layout.row_shift[layout.home] - layout._first[0], layout.column_shift[layout.home] - layout._first[1]]
    on = layout._lookup >= 0
    out = np.zeros(layout.count, dtype=bool)
    out[layout._lookup[on]] = labels[on] == home_label
    return out


_STEPS = ((0, 1, 1.0), (1, 0, 1.0), (1, 1, math.sqrt(2.0)), (1, -1, math.sqrt(2.0)))
"""The four forward steps of the 8-connected lattice, with their lengths in cells."""


def geodesic_km(layout: Layout, passable: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """Return the shortest path length from any source to each placement through passable placements.

    Paths step between 8-connected placements (one cell straight or diagonally), so a distance goes round a barrier
    lobe or a gap in the data instead of across it.

    Parameters
    ----------
    layout : Layout
        The placements.
    passable : numpy.ndarray
        Booleans, one per placement: the placements a path may visit. Sources are passable.
    sources : numpy.ndarray
        Booleans, one per placement: where every path starts, at distance zero.

    Returns
    -------
    numpy.ndarray
        Distances in kilometres, ``inf`` where no path exists.

    Raises
    ------
    ValueError
        If either array does not hold one value per placement, or there is no source.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1000.0, 1000.0, rows=1, columns=4, crs="T")
    >>> lay = layout(CellWeightMask(grid, [0], [1.0], 1.0e6), np.zeros((1, 4)))
    >>> geodesic_km(lay, np.array([True, True, False, True]), np.array([True, False, False, False])).tolist()
    [0.0, 1.0, inf, inf]
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    go = np.asarray(passable, dtype=bool)
    start = np.asarray(sources, dtype=bool)
    if go.shape != (layout.count,) or start.shape != (layout.count,):
        raise ValueError(f"passable and sources must hold one boolean per placement ({layout.count}).")
    if not start.any():
        raise ValueError("At least one placement must be a source.")
    go = go | start
    index = layout.dense(np.arange(layout.count), -1)
    allowed = layout.dense(go, False)
    tails, heads, lengths = [], [], []
    rows, columns = index.shape
    for dr, dc, steps in _STEPS:
        r0, r1 = max(0, -dr), rows - max(0, dr)
        c0, c1 = max(0, -dc), columns - max(0, dc)
        a = index[r0:r1, c0:c1]
        b = index[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        both = allowed[r0:r1, c0:c1] & allowed[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        tails.append(a[both])
        heads.append(b[both])
        lengths.append(np.full(int(both.sum()), steps * layout.cell_km))
    tail = np.concatenate(tails)
    head = np.concatenate(heads)
    length = np.concatenate(lengths)
    graph = coo_matrix((np.r_[length, length], (np.r_[tail, head], np.r_[head, tail])),
                       shape=(layout.count, layout.count)).tocsr()
    return dijkstra(graph, directed=True, indices=np.flatnonzero(start), min_only=True)


def sector_of(layout: Layout, sectors: int = 8) -> np.ndarray:
    """Return each placement's bearing sector from the basin's own placement.

    Parameters
    ----------
    layout : Layout
        The placements.
    sectors : int, default 8
        The number of equal sectors; sector 0 is centred on north (row 0 is the bottom row) and they run clockwise.

    Returns
    -------
    numpy.ndarray
        Sector numbers, ``int64``; the basin's own placement is in sector 0.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=3, columns=3, crs="T")
    >>> lay = layout(CellWeightMask(grid, [4], [1.0], 1.0), np.zeros((3, 3)))
    >>> sector_of(lay, 4).reshape(3, 3).tolist()
    [[2, 2, 2], [3, 0, 1], [0, 0, 0]]
    """
    count = int(sectors)
    angle = np.arctan2(layout.column_shift.astype(np.float64), layout.row_shift.astype(np.float64))
    return (np.round(angle / (2.0 * np.pi / count)).astype(np.int64)) % count


def reference_disc(layout: Layout, distance_km: np.ndarray, basin_area_km2: float) -> np.ndarray:
    """Return the nearest placements whose number covers the basin's area: the reference disc.

    Parameters
    ----------
    layout : Layout
        The placements.
    distance_km : numpy.ndarray
        Each placement's distance from the basin's own (``geodesic_km``), ``inf`` where unreachable.
    basin_area_km2 : float
        The basin's area.

    Returns
    -------
    numpy.ndarray
        Booleans: the placements no farther than the one at which their count times a cell's area first reaches the
        basin's area, every placement tied at that distance included; every reachable placement if they are fewer.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1000.0, 1000.0, rows=1, columns=5, crs="T")
    >>> lay = layout(CellWeightMask(grid, [2], [1.0], 1.0e6), np.zeros((1, 5)))
    >>> reference_disc(lay, np.array([2.0, 1.0, 0.0, 1.0, 2.0]), 2.0).tolist()
    [False, True, True, True, False]
    """
    distance = np.asarray(distance_km, dtype=np.float64)
    reachable = np.isfinite(distance)
    needed = max(1, math.ceil(float(basin_area_km2) / layout.cell_km ** 2 - 1e-9))
    finite = np.sort(distance[reachable])
    if finite.size <= needed:
        return reachable
    return reachable & (distance <= finite[needed - 1])


def touches(layout: Layout, cells: np.ndarray) -> np.ndarray:
    """Return the placements whose footprint, widened by one cell, reaches any of the given cells.

    Parameters
    ----------
    layout : Layout
        The placements.
    cells : numpy.ndarray
        ``grid.shape`` booleans.

    Returns
    -------
    numpy.ndarray
        Booleans, one per placement.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=5, crs="T")
    >>> lay = layout(CellWeightMask(grid, [0], [1.0], 1.0), np.zeros((1, 5)))
    >>> touches(lay, np.array([[False, False, False, False, True]])).tolist()
    [False, False, False, True, True]
    """
    from scipy import ndimage

    target = ndimage.binary_dilation(np.asarray(cells, dtype=bool), structure=np.ones((3, 3), dtype=bool))
    rows_of, columns_of = np.divmod(layout.mask.cell_indices, layout.grid.columns)
    height, width = layout._lookup.shape
    reached = np.zeros((height, width), dtype=bool)
    for row, column in zip(rows_of, columns_of, strict=True):
        r, c = int(row) + layout._first[0], int(column) + layout._first[1]
        reached |= target[r:r + height, c:c + width]
    return reached[layout.row_shift - layout._first[0], layout.column_shift - layout._first[1]]


def _slide(layout: Layout, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Return the kept-shift raster and, per mask cell, the grid window each shift raster cell lands on."""
    rows_of, columns_of = np.divmod(layout.mask.cell_indices, layout.grid.columns)
    kept = layout.dense(np.asarray(keep, dtype=bool), False)
    return kept, rows_of + layout._first[0], columns_of + layout._first[1], kept.shape[0], kept.shape[1]


def covered_cells(layout: Layout, keep: np.ndarray) -> np.ndarray:
    """Return the grid cells any kept footprint covers.

    Parameters
    ----------
    layout : Layout
        The placements.
    keep : numpy.ndarray
        Booleans, one per placement.

    Returns
    -------
    numpy.ndarray
        ``grid.shape`` booleans, row 0 at the bottom.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=4, crs="T")
    >>> lay = layout(CellWeightMask(grid, [1], [1.0], 1.0), np.zeros((1, 4)))
    >>> covered_cells(lay, np.array([False, True, True, False])).astype(int).tolist()
    [[0, 1, 1, 0]]
    """
    kept, rows, columns, height, width = _slide(layout, keep)
    covered = np.zeros(layout.grid.shape, dtype=bool)
    for r, c in zip(rows, columns, strict=True):
        covered[r:r + height, c:c + width] |= kept
    return covered


def union_polygon(layout: Layout, keep: np.ndarray) -> Any:
    """Return the union of the kept footprints' cells, in the grid's coordinates, for maps.

    Each covered row is merged into runs of adjacent cells before the union, so a domain of thousands of placements
    unions a few thousand rectangles rather than every cell. The polygon is a picture of the domain: the domain itself
    is the set of placements.

    Parameters
    ----------
    layout : Layout
        The placements.
    keep : numpy.ndarray
        Booleans, one per placement.

    Returns
    -------
    shapely.Geometry
        The covered cells merged: a ``Polygon`` or ``MultiPolygon``, empty when nothing is kept.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=4, crs="T")
    >>> lay = layout(CellWeightMask(grid, [1], [1.0], 1.0), np.zeros((1, 4)))
    >>> union_polygon(lay, np.array([False, True, True, False])).bounds
    (1.0, 0.0, 3.0, 1.0)
    """
    import shapely

    covered = covered_cells(layout, keep)
    grid = layout.grid
    padded = np.zeros((covered.shape[0], covered.shape[1] + 2), dtype=np.int8)
    padded[:, 1:-1] = covered
    change = np.diff(padded, axis=1)
    start_row, start_column = np.nonzero(change == 1)
    end_row, end_column = np.nonzero(change == -1)
    if start_row.size == 0:
        return shapely.Polygon()
    x0 = grid.origin_x + start_column * grid.cell_width
    x1 = grid.origin_x + end_column * grid.cell_width
    y0 = grid.origin_y + start_row * grid.cell_height
    return shapely.union_all(shapely.box(x0, y0, x1, y0 + grid.cell_height))


def spill_report(layout: Layout, keep: np.ndarray, outside: np.ndarray, *,
                 outside_share_days: np.ndarray | None = None, worst: int = 20) -> dict:
    """Report how much of a domain lies across the barrier: per placement, for the domain and per storm day.

    Parameters
    ----------
    layout : Layout
        The placements.
    keep : numpy.ndarray
        Booleans, one per placement: the domain.
    outside : numpy.ndarray
        ``grid.shape`` fractions outside the barrier (``outside_coverage``).
    outside_share_days : numpy.ndarray, optional
        ``(days, placements)`` share of each day's footprint rain that falls across the barrier. Default none.
    worst : int, default 20
        How many of the worst storm days to list.

    Returns
    -------
    dict
        ``placements``: ``index``, ``share`` and ``reach_km`` (the farthest footprint cell across the barrier, from
        its centre to the nearest cell wholly inside) of every kept placement; ``domain``: ``mean_share``,
        ``max_share``, ``area_km2`` (the cells the footprints cover) and ``across_km2`` and ``across_percent`` (their
        area across the barrier); ``storms``: None, or ``days_over_half`` (kept placement-days with more than half the
        rain across) and ``worst`` (``day``, ``placement``, ``share``, largest share first).

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1000.0, 1000.0, rows=1, columns=4, crs="T")
    >>> outside = np.array([[0.0, 0.0, 1.0, 1.0]])
    >>> lay = layout(CellWeightMask(grid, [1], [1.0], 1.0e6), outside)
    >>> spill_report(lay, np.array([True, True, True, False]), outside)["domain"]["across_km2"]
    1.0
    """
    from scipy import ndimage

    flags = np.asarray(keep, dtype=bool)
    outside = np.asarray(outside, dtype=np.float64)
    reach_cells = ndimage.distance_transform_edt(outside > 0.0)
    kept, rows, columns, height, width = _slide(layout, np.ones(layout.count, dtype=bool))
    reach = np.zeros(kept.shape, dtype=np.float64)
    for r, c in zip(rows, columns, strict=True):
        np.maximum(reach, reach_cells[r:r + height, c:c + width], out=reach)
    index = np.flatnonzero(flags)
    reach_km = reach[layout.row_shift[index] - layout._first[0], layout.column_shift[index] - layout._first[1]] * layout.cell_km
    covered = covered_cells(layout, flags)
    cell_km2 = layout.cell_km ** 2
    area = float(covered.sum()) * cell_km2
    across = float(outside[covered].sum()) * cell_km2
    share = layout.spill[index]
    report = {
        "placements": {"index": index, "share": share, "reach_km": reach_km},
        "domain": {"mean_share": float(share.mean()) if index.size else 0.0,
                   "max_share": float(share.max()) if index.size else 0.0,
                   "area_km2": area, "across_km2": across, "across_percent": 100.0 * across / area if area else 0.0},
        "storms": None,
    }
    if outside_share_days is not None:
        days = np.asarray(outside_share_days)[:, index]
        day, column = np.nonzero(days > 0.5)
        values = days[day, column].astype(np.float64)
        order = np.lexsort((index[column], day, -values))[:int(worst)]
        report["storms"] = {"days_over_half": int(day.size),
                            "worst": [{"day": int(day[k]), "placement": int(index[column[k]]), "share": float(values[k])}
                                      for k in order]}
    return report


def placement_region(layout: Layout, keep: np.ndarray) -> ValidPlacementRegion:
    """Export kept placements as a valid-placement region built from their indices.

    Parameters
    ----------
    layout : Layout
        The placements.
    keep : numpy.ndarray
        Booleans, one per placement.

    Returns
    -------
    ValidPlacementRegion
        The kept placements as flat indices of the shifted anchor cell. Its coverage tolerance is 0: the placements
        come from the spill-share rule, which a build record states, not from a per-cell cover rule.

    Raises
    ------
    ValueError
        If ``keep`` does not hold one boolean per placement.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=4, crs="T")
    >>> lay = layout(CellWeightMask(grid, [1], [1.0], 1.0), np.zeros((1, 4)))
    >>> placement_region(lay, np.array([True, True, False, False])).placement_indices.tolist()
    [0, 1]
    """
    flags = np.asarray(keep, dtype=bool)
    if flags.shape != (layout.count,):
        raise ValueError(f"keep must hold one boolean per placement ({layout.count}); got shape {flags.shape}.")
    anchor_row, anchor_column = watershed_anchor(layout.mask)
    columns = layout.grid.columns
    flat = (anchor_row + layout.row_shift[flags]) * columns + anchor_column + layout.column_shift[flags]
    return ValidPlacementRegion(layout.grid, np.sort(flat), anchor_row, anchor_column, 0.0)
