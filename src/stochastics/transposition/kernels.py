"""The prepared storm-response kernels of a bound storm catalog, in pure Python.

``ResponseKernels`` holds the basin-average depth kernel, the per-sub-basin mean-areal-precipitation hyetograph
kernel, and the per-storm valid-placement sets composing the geometric ``ValidPlacementRegion`` with each storm's
footprint coverage.

``ResponseKernels.prepare`` builds every derived structure once: the watershed cells' rows,
columns and climatology-premultiplied weights, the covered-cell bounding box, the sub-basin
caches, each storm block collapsed over time into a per-footprint-cell float64 field
(RainyDay's "passrain" trick), and the composed placement sets. The kernel methods then read
only that immutable state. Every reduction follows a fixed loop order (a pair depth is
``multiplier * sum_i(weighted[i] * collapsed[local_i]) / weight_sum`` with the sum taken
sequentially in watershed-cell order; the hyetographs accumulate cell by cell). The depth
gathers run in compiled loops (``stochastics._kernels.transposition``) that sum each placement
sequentially from a zero accumulator and spread only independent placements over threads; the
hyetograph writers are NumPy gathers with ``numpy.cumsum`` along the cell axis. Both orders are
fixed, so the results are bit-identical on every platform.

Placement convention: a placement index is a row-major flat index of the shifted position of
the watershed's anchor cell, exactly as ``ValidPlacementRegion`` encodes it. The kernels read
storm data at the shifted watershed cell (the watershed translated by the placement offset
samples the observed field where it lands); the optional climatology adjustment multiplies
at the fixed watershed cell and is gathered into the mask weights at preparation. Footprint
exclusion is exact: the watershed's covered-cell bounding box, shifted by the placement
offset, must lie inside the storm's footprint window.

References: Wright, D.B., Mantilla, R., Peters-Lidard, C.D. (2017), A remote sensing-based
tool for assessing rainfall-driven hazards, Environmental Modelling and Software 90 (the
passrain time-collapse); Wright, D.B., Yu, G., England, J.F. (2020), Six decades of rainfall
and flood frequency analysis using stochastic storm transposition, Journal of Hydrology 585.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Iterable

import numpy as np

from stochastics._kernels import transposition as _compiled
from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry.grid import Grid
from stochastics.geometry.mask import CellWeightMask
from stochastics.geometry.placements import ValidPlacementRegion

__all__ = ["ResponseKernels"]


def _read_only(array: np.ndarray) -> np.ndarray:
    """Return an array with its write flag cleared."""
    array.flags.writeable = False
    return array


def _sequential_row_sums(products: np.ndarray) -> np.ndarray:
    """Sum each row of a two-dimensional float64 array sequentially from a zero accumulator.

    ``numpy.cumsum`` adds left to right; adding ``+0.0`` to the first column first matches a
    ``sum = 0.0; sum += ...`` start exactly (it turns a leading negative zero into a
    positive one and changes nothing else).
    """
    if products.shape[1] == 0:
        return np.zeros(products.shape[0], dtype=np.float64)
    products[:, 0] += 0.0
    return np.cumsum(products, axis=1)[:, -1]


class ResponseKernels:
    """The prepared storm-response kernels of a catalog bound to a watershed and placement region.

    Construction checks types only. ``prepare`` validates the structural composition (grid
    identity across every bound piece, non-empty masks, a non-empty placement region) and
    builds the derived state; the kernel methods require it. The instance is immutable after
    preparation and shares the catalog, the masks and the region by reference.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The bound storm catalog.
    watershed : stochastics.geometry.CellWeightMask
        The watershed cell-weight mask on the catalog grid.
    placement_region : stochastics.geometry.ValidPlacementRegion
        The geometric valid-placement region of the watershed inside the transposition domain.
    sub_basin_masks : iterable of stochastics.geometry.CellWeightMask, optional
        The per-sub-basin masks of the hyetograph kernel; the list is copied, the masks are
        held by reference. None, the default, binds no sub-basins.

    Raises
    ------
    TypeError
        If the catalog, watershed or region is not of the expected type, or a sub-basin entry
        is not a ``CellWeightMask``.

    See Also
    --------
    stochastics.transposition.enumeration.TranspositionEnumeration : The exact pair sweep over prepared kernels.
    stochastics.transposition.depth_table.TranspositionDepthTable : The nominal pair measure.

    Notes
    -----
    Preparation costs one pass over every storm block (the time collapse) plus an O(1)
    footprint test per (storm, placement). The collapsed fields add 8 bytes per footprint
    cell per storm; a storm whose footprint excludes nothing shares the region's placement
    array by reference.

    Examples
    --------
    >>> from datetime import datetime
    >>> import numpy as np
    >>> from stochastics.catalog import CatalogStorm, StormCatalog
    >>> from stochastics.geometry import CellWeightMask, Grid, valid_placements
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=4, crs="T")
    >>> storm = CatalogStorm(np.array([[[1.0, 2.0, 3.0, 4.0]]], dtype=np.float32), 0, 0, 1.0,
    ...                      datetime(2000, 6, 1), 0, 3, 4.0, 40.0)
    >>> catalog = StormCatalog(grid, [storm], 40.0, 72.0, 24.0)
    >>> watershed = CellWeightMask(grid, [0], [1.0], 1.0)
    >>> domain = CellWeightMask(grid, range(4), [1.0] * 4, 4.0)
    >>> kernels = ResponseKernels(catalog, watershed, valid_placements(watershed, domain)).prepare()
    >>> kernels.enumerate_basin_average_depths(0).tolist()
    [1.0, 2.0, 3.0, 4.0]
    """

    __slots__ = ("_catalog", "_watershed", "_region", "_sub_basins", "_prepared", "_rows", "_columns",
                 "_weighted", "_weight_sum", "_box", "_sub_rows", "_sub_columns", "_sub_weighted",
                 "_sub_weight_sums", "_sub_basins_outside", "_collapsed", "_valid", "_storms_without", "_field_offsets",
                 "_collapsed_flat", "_sweep")

    def __init__(self, catalog: StormCatalog, watershed: CellWeightMask, placement_region: ValidPlacementRegion,
                 sub_basin_masks: Iterable[CellWeightMask] | None = None) -> None:
        if not isinstance(catalog, StormCatalog):
            raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
        if not isinstance(watershed, CellWeightMask):
            raise TypeError(f"watershed must be a CellWeightMask; got {type(watershed).__name__}.")
        if not isinstance(placement_region, ValidPlacementRegion):
            raise TypeError(f"placement_region must be a ValidPlacementRegion; got {type(placement_region).__name__}.")
        masks: tuple[CellWeightMask, ...] = ()
        if sub_basin_masks is not None:
            if isinstance(sub_basin_masks, (str, bytes, CellWeightMask)):
                raise TypeError("sub_basin_masks must be an iterable of CellWeightMask.")
            masks = tuple(sub_basin_masks)
            for index, mask in enumerate(masks):
                if not isinstance(mask, CellWeightMask):
                    raise TypeError(f"The sub-basin mask at index {index} is not a CellWeightMask; "
                                    f"got {type(mask).__name__}.")
        self._catalog = catalog
        self._watershed = watershed
        self._region = placement_region
        self._sub_basins = masks
        self._prepared = False
        self._rows = np.zeros(0, dtype=np.int64)
        self._columns = np.zeros(0, dtype=np.int64)
        self._weighted = np.zeros(0, dtype=np.float64)
        self._weight_sum = 0.0
        self._box = (0, 0, 0, 0)
        self._sub_rows: tuple[np.ndarray, ...] = ()
        self._sub_columns: tuple[np.ndarray, ...] = ()
        self._sub_weighted: tuple[np.ndarray, ...] = ()
        self._sub_weight_sums = np.zeros(0, dtype=np.float64)
        self._sub_basins_outside: tuple[int, ...] = ()
        self._collapsed: tuple[np.ndarray, ...] = ()
        self._valid: tuple[np.ndarray, ...] = ()
        self._storms_without: tuple[int, ...] = ()
        # Every storm's collapsed field lives in one flat array (the per-storm fields are views of
        # it), so a compiled loop can reach all of them at once; the sweep inputs are built lazily.
        self._field_offsets = np.zeros(1, dtype=np.int64)
        self._collapsed_flat = np.zeros(0, dtype=np.float64)
        self._sweep: tuple[np.ndarray, ...] | None = None

    # -- bound pieces -------------------------------------------------------------------------

    @property
    def catalog(self) -> StormCatalog:
        """The bound catalog."""
        return self._catalog

    @property
    def watershed(self) -> CellWeightMask:
        """The watershed mask."""
        return self._watershed

    @property
    def placement_region(self) -> ValidPlacementRegion:
        """The geometric valid-placement region the composed sets refine."""
        return self._region

    @property
    def sub_basin_masks(self) -> tuple[CellWeightMask, ...]:
        """The per-sub-basin masks (empty when no sub-basins are bound)."""
        return self._sub_basins

    @property
    def is_prepared(self) -> bool:
        """True once ``prepare`` has built the derived state."""
        return self._prepared

    # -- prepared state -----------------------------------------------------------------------

    @property
    def watershed_weight_sum(self) -> float:
        """The watershed's plain weight sum (no climatology), the kernel denominator; 0 before preparation."""
        return self._weight_sum

    @property
    def watershed_rows(self) -> np.ndarray:
        """The watershed cells' grid rows in mask order (read-only; empty before preparation)."""
        return self._rows

    @property
    def watershed_columns(self) -> np.ndarray:
        """The watershed cells' grid columns in mask order (read-only; empty before preparation)."""
        return self._columns

    @property
    def watershed_weighted(self) -> np.ndarray:
        """The watershed weights premultiplied by the climatology adjustment at each cell (read-only)."""
        return self._weighted

    @property
    def watershed_bounding_box(self) -> tuple[int, int, int, int]:
        """The watershed's covered-cell bounding box ``(min_row, max_row, min_column, max_column)``."""
        return self._box

    @property
    def sub_basin_weight_sums(self) -> np.ndarray:
        """The plain weight sum of every sub-basin mask, in mask order (read-only)."""
        return self._sub_weight_sums

    @property
    def sub_basins_outside_watershed(self) -> tuple[int, ...]:
        """The sub-basin indices whose bounding boxes escape the watershed's (a validation error)."""
        return self._sub_basins_outside

    @property
    def storms_without_placements(self) -> tuple[int, ...]:
        """The storm indices whose composed placement sets are empty (a validation error)."""
        return self._storms_without

    def sub_basin_cells(self, sub_basin_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return one sub-basin's cached rows, columns and climatology-premultiplied weights.

        Parameters
        ----------
        sub_basin_index : int
            The mask's index in ``sub_basin_masks``.

        Returns
        -------
        tuple of numpy.ndarray
            ``(rows, columns, weighted)``, read-only and parallel to the mask's cells.

        Raises
        ------
        RuntimeError
            If the kernels are not prepared.
        """
        self._require_prepared("reading sub-basin caches")
        index = self._sub_basin(sub_basin_index)
        return (self._sub_rows[index], self._sub_columns[index], self._sub_weighted[index])

    def collapsed_field(self, storm_index: int) -> np.ndarray:
        """Return one storm's time-collapsed field: ``sum_t block[t, r, c]`` in float64, footprint-flat.

        Parameters
        ----------
        storm_index : int
            The storm's catalog index.

        Returns
        -------
        numpy.ndarray
            The read-only float64 array of length ``footprint_rows * footprint_columns``.

        Raises
        ------
        RuntimeError
            If the kernels are not prepared.
        ValueError
            If ``storm_index`` is outside the catalog.
        """
        self._require_prepared("reading collapsed fields")
        return self._collapsed[self._storm(storm_index)]

    def valid_placements(self, storm_index: int) -> np.ndarray:
        """Return one storm's composed valid-placement set, the placements its footprint fully covers.

        Parameters
        ----------
        storm_index : int
            The storm's catalog index.

        Returns
        -------
        numpy.ndarray
            The read-only ``int64`` placement indices, strictly increasing; the region's own
            array when the footprint excludes nothing.

        Raises
        ------
        RuntimeError
            If the kernels are not prepared.
        ValueError
            If ``storm_index`` is outside the catalog.
        """
        self._require_prepared("reading placement sets")
        return self._valid[self._storm(storm_index)]

    # -- validation ---------------------------------------------------------------------------

    def validate_sub_basin_partition(self) -> tuple[bool, list[str]]:
        """Validate that the sub-basins form a complete cellwise partition of the watershed.

        Callers claiming a complete basin call this method; general kernel queries may extract
        selected sub-areas and skip it. Cell fractions must agree within 1e-12; a mask's area
        must agree with its weight sum within a relative 1e-10.

        Returns
        -------
        tuple
            ``(is_valid, messages)``; each message starts with ``"Error: "``.
        """
        valid, messages = self._validate_structure()
        if not valid:
            return (False, messages)
        self._validate_mask_weights(self._watershed, "watershed", messages)
        for mask in self._sub_basins:
            self._validate_mask_weights(mask, "sub-basin", messages)
        if messages:
            return (False, messages)
        if not self._sub_basins:
            return (False, ["Error: A complete sub-basin partition is required."])
        watershed_cells = self._watershed.cell_indices
        sums = np.zeros(self._watershed.count, dtype=np.float64)
        for mask in self._sub_basins:
            positions = np.searchsorted(watershed_cells, mask.cell_indices)
            for i in range(mask.count):
                position = int(positions[i])
                if position >= watershed_cells.size or watershed_cells[position] != mask.cell_indices[i]:
                    return (False, [f"Error: Sub-basin partition includes cell {int(mask.cell_indices[i])} "
                                    "outside the watershed."])
                sums[position] += mask.weights[i]
        for i in range(sums.size):
            if abs(sums[i] - self._watershed.weights[i]) > 1e-12:
                return (False, [f"Error: Sub-basin partition has an overlap or gap at watershed cell "
                                f"{int(watershed_cells[i])}."])
        return (True, messages)

    @staticmethod
    def _validate_mask_weights(mask: CellWeightMask, name: str, messages: list[str]) -> None:
        """Check sparse cell bounds, finite fractions and area consistency of one mask."""
        total = 0.0
        cell_count = mask.grid.cell_count
        for i in range(mask.count):
            cell = int(mask.cell_indices[i])
            weight = float(mask.weights[i])
            if cell < 0 or cell >= cell_count or not math.isfinite(weight) or weight < 0.0 or weight > 1.0 + 1e-12:
                messages.append(f"Error: The {name} partition mask has invalid cell indices or fractions.")
                return
            total += weight
        area = total * mask.grid.cell_area
        if (not math.isfinite(area) or area <= 0.0 or not math.isfinite(mask.total_area)
                or abs(area - mask.total_area) > 1e-10 * area):
            messages.append(f"Error: The {name} partition mask area must equal its cell-weight area.")

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the kernel composition, preparing the kernels when the structure is valid.

        Structural errors: the watershed, placement region or a sub-basin mask on a different
        grid than the catalog (origin, cell size, dimensions and CRS token must all match); an
        empty watershed or sub-basin mask; an empty geometric placement region. When the
        structure is valid, validation prepares the kernels and additionally reports sub-basin
        masks escaping the watershed's bounding box and storms with empty composed placement
        sets. Catalog content is the concern of ``StormCatalog.validate``.

        Returns
        -------
        tuple
            ``(is_valid, messages)``; each message starts with ``"Error: "``.
        """
        is_valid, messages = self._validate_structure()
        if not is_valid:
            return (False, messages)
        self.prepare()
        for index in self._sub_basins_outside:
            is_valid = False
            messages.append(f"Error: Sub-basin mask {index} extends outside the watershed's covered-cell bounding "
                            "box; sub-basins must partition the watershed.")
        for index in self._storms_without:
            is_valid = False
            storm = self._catalog.storms[index]
            messages.append(f"Error: Storm {index} ({storm.storm_date.strftime('%Y-%m-%d')}) admits no valid "
                            "placement; its footprint never covers the shifted watershed.")
        return (is_valid, messages)

    def _check_grid(self, grid: Grid, name: str, messages: list[str]) -> bool:
        """Check one bound grid for structural identity with the catalog grid."""
        expected = self._catalog.grid
        matches = (grid.rows == expected.rows and grid.columns == expected.columns
                   and grid.origin_x == expected.origin_x and grid.origin_y == expected.origin_y
                   and grid.cell_width == expected.cell_width and grid.cell_height == expected.cell_height
                   and grid.has_same_crs(expected))
        if not matches:
            messages.append(f"Error: The {name} grid does not match the catalog grid (origin, cell size, dimensions, "
                            "and CRS token must all be identical).")
        return matches

    def _validate_structure(self) -> tuple[bool, list[str]]:
        """Run the structural half of ``validate`` without preparing."""
        messages: list[str] = []
        is_valid = self._check_grid(self._watershed.grid, "watershed mask", messages)
        is_valid = self._check_grid(self._region.grid, "placement region", messages) and is_valid
        for index, mask in enumerate(self._sub_basins):
            is_valid = self._check_grid(mask.grid, f"sub-basin mask {index}", messages) and is_valid
            if mask.count == 0:
                is_valid = False
                messages.append(f"Error: Sub-basin mask {index} is empty.")
        if self._watershed.count == 0:
            is_valid = False
            messages.append("Error: The watershed mask is empty.")
        if self._region.count == 0:
            is_valid = False
            messages.append("Error: The geometric valid-placement region is empty; the watershed does not fit "
                            "inside the transposition domain.")
        return (is_valid, messages)

    # -- preparation --------------------------------------------------------------------------

    def prepare(self) -> ResponseKernels:
        """Build the derived kernel state. Idempotent.

        Caches the mask arrays with the climatology gathered into the weights, collapses every
        storm block over time, and composes the per-storm valid-placement sets.

        Returns
        -------
        ResponseKernels
            This instance, prepared.

        Raises
        ------
        ValueError
            If the structural composition is invalid (grid mismatches or empty masks).
        """
        if self._prepared:
            return self
        is_valid, messages = self._validate_structure()
        if not is_valid:
            raise ValueError("The kernel composition is invalid: " + " ".join(messages))

        rows, columns, weighted, weight_sum, box = self._cache_mask(self._watershed)
        self._rows, self._columns, self._weighted, self._weight_sum, self._box = rows, columns, weighted, weight_sum, box

        sub_rows: list[np.ndarray] = []
        sub_columns: list[np.ndarray] = []
        sub_weighted: list[np.ndarray] = []
        sub_sums = np.zeros(len(self._sub_basins), dtype=np.float64)
        outside: list[int] = []
        for s, mask in enumerate(self._sub_basins):
            s_rows, s_columns, s_weighted, s_sum, s_box = self._cache_mask(mask)
            sub_rows.append(s_rows)
            sub_columns.append(s_columns)
            sub_weighted.append(s_weighted)
            sub_sums[s] = s_sum
            if s_box[0] < box[0] or s_box[1] > box[1] or s_box[2] < box[2] or s_box[3] > box[3]:
                outside.append(s)
        self._sub_rows, self._sub_columns, self._sub_weighted = tuple(sub_rows), tuple(sub_columns), tuple(sub_weighted)
        self._sub_weight_sums = _read_only(sub_sums)
        self._sub_basins_outside = tuple(outside)

        geometric = self._region.placement_indices
        grid_columns = self._catalog.grid.columns
        row_offsets = geometric // grid_columns - self._region.anchor_row
        column_offsets = geometric % grid_columns - self._region.anchor_column
        flat, offsets = self._allocate_fields(self._catalog)
        collapsed: list[np.ndarray] = []
        valid: list[np.ndarray] = []
        without: list[int] = []
        for j, storm in enumerate(self._catalog.storms):
            field = flat[offsets[j]:offsets[j + 1]]
            self._collapse_over_time(storm, field)
            # The block was just decoded: scan it now for the catalog's validation, which then reads no block.
            storm._block_scan()
            collapsed.append(_read_only(field.view()))
            min_row_offset = storm.footprint_row - box[0]
            max_row_offset = storm.footprint_row + storm.footprint_rows - 1 - box[1]
            min_column_offset = storm.footprint_column - box[2]
            max_column_offset = storm.footprint_column + storm.footprint_columns - 1 - box[3]
            admitted = ((row_offsets >= min_row_offset) & (row_offsets <= max_row_offset)
                        & (column_offsets >= min_column_offset) & (column_offsets <= max_column_offset))
            if bool(admitted.all()):
                valid.append(geometric)
            else:
                subset = _read_only(geometric[admitted])
                valid.append(subset)
                if subset.size == 0:
                    without.append(j)
        self._collapsed = tuple(collapsed)
        self._collapsed_flat = _read_only(flat)
        self._field_offsets = _read_only(offsets)
        self._valid = tuple(valid)
        self._storms_without = tuple(without)
        self._prepared = True
        return self

    def shares_preparation(self, other: ResponseKernels) -> bool:
        """Whether two kernels hold the same prepared state object for object (``with_catalog`` made one of them).

        Parameters
        ----------
        other : ResponseKernels
            The other kernels.

        Returns
        -------
        bool
            True when both are prepared over the same masks and region and share their collapsed fields.
        """
        return (isinstance(other, ResponseKernels) and self._prepared and other._prepared
                and self._collapsed_flat is other._collapsed_flat and self._watershed is other._watershed
                and self._region is other._region and len(self._sub_basins) == len(other._sub_basins)
                and all(a is b for a, b in zip(self._sub_basins, other._sub_basins, strict=True)))

    def with_catalog(self, catalog: StormCatalog) -> ResponseKernels:
        """Bind prepared kernels to a catalog derived by a rate or selection-weight change, preparing nothing.

        The prepared state (mask caches, collapsed fields, placement sets) depends on the grid, the climatology and
        the storms only, so a catalog that holds this catalog's storm objects on the same grid with the same
        climatology (``StormCatalog.with_arrival_rate``, ``StormCatalog.with_selection_weights``) shares it by
        reference: no block is decoded.

        Parameters
        ----------
        catalog : stochastics.catalog.StormCatalog
            The derived catalog.

        Returns
        -------
        ResponseKernels
            Prepared kernels of ``catalog`` with this binding's masks and region; this instance when ``catalog`` is
            its own.

        Raises
        ------
        TypeError
            If ``catalog`` is not a ``StormCatalog``.
        ValueError
            If the catalog holds other storm objects, another grid or another climatology adjustment (prepare
            kernels for it instead).
        """
        if not isinstance(catalog, StormCatalog):
            raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
        if catalog is self._catalog:
            return self.prepare()
        mine, theirs = self._catalog.climatology_adjustment, catalog.climatology_adjustment
        same_climatology = (mine is theirs or (mine is not None and theirs is not None
                                                and mine.tobytes() == theirs.tobytes()))
        if (len(catalog.storms) != len(self._catalog.storms)
                or not all(a is b for a, b in zip(catalog.storms, self._catalog.storms, strict=True))
                or catalog.grid != self._catalog.grid or not same_climatology):
            raise ValueError("catalog: a rate-only rebinding needs this catalog's storm objects, grid and climatology; "
                             "prepare kernels for another catalog.")
        self.prepare()
        kernels = ResponseKernels(catalog, self._watershed, self._region, self._sub_basins)
        for name in ResponseKernels.__slots__:
            if name != "_catalog":
                object.__setattr__(kernels, name, getattr(self, name))
        return kernels

    @staticmethod
    def _allocate_fields(catalog: StormCatalog) -> tuple[np.ndarray, np.ndarray]:
        """Allocate the flat collapsed-field array and each storm's start offset in it."""
        sizes = np.array([storm.footprint_rows * storm.footprint_columns for storm in catalog.storms], dtype=np.int64)
        offsets = np.zeros(sizes.size + 1, dtype=np.int64)
        np.cumsum(sizes, out=offsets[1:])
        return np.empty(int(offsets[-1]), dtype=np.float64), offsets

    def _sweep_inputs(self) -> tuple[np.ndarray, ...]:
        """Return the flat arrays the compiled enumeration sweep reads, built once per prepared binding.

        ``(placements, placement_offsets, footprint_rows, footprint_columns, footprint_widths)``:
        every storm's valid placements back to back, and per storm its footprint origin and width.
        """
        if self._sweep is None:
            storms = self._catalog.storms
            counts = np.array([v.size for v in self._valid], dtype=np.int64)
            placement_offsets = np.zeros(counts.size + 1, dtype=np.int64)
            np.cumsum(counts, out=placement_offsets[1:])
            placements = (np.concatenate(self._valid) if self._valid else np.zeros(0, dtype=np.int64)).astype(np.int64)
            self._sweep = (placements, placement_offsets,
                           np.array([storm.footprint_row for storm in storms], dtype=np.int64),
                           np.array([storm.footprint_column for storm in storms], dtype=np.int64),
                           np.array([storm.footprint_columns for storm in storms], dtype=np.int64))
        return self._sweep

    @classmethod
    def _restore(cls, catalog: StormCatalog, watershed: CellWeightMask, placement_region: ValidPlacementRegion,
                 sub_basin_masks: Iterable[CellWeightMask] | None, state: dict[str, object]) -> ResponseKernels:
        """Rebuild prepared kernels from saved state without preprocessing (the prepared-kernels cache reader).

        ``state`` holds, under the names the cache contract lists, the watershed rows, columns,
        weighted values, weight sum and bounding box, the sub-basin rows, columns, weighted
        values and weight sums (lists by sub-basin), the collapsed fields and placement sets
        (lists by storm, a placement set being the region's own array when shared), and the two
        diagnostic index tuples. Every array is frozen here; the structural composition is
        validated as ``prepare`` validates it.
        """
        kernels = cls(catalog, watershed, placement_region, sub_basin_masks)
        is_valid, messages = kernels._validate_structure()
        if not is_valid:
            raise ValueError("The kernel composition is invalid: " + " ".join(messages))
        storm_count = len(catalog.storms)
        sub_basin_count = len(kernels._sub_basins)
        rows = _read_only(np.array(state["watershed_rows"], dtype=np.int64))
        columns = _read_only(np.array(state["watershed_columns"], dtype=np.int64))
        weighted = _read_only(np.array(state["watershed_weighted"], dtype=np.float64))
        if not rows.shape == columns.shape == weighted.shape == (watershed.count,):
            raise ValueError("The prepared watershed arrays do not match the watershed mask.")
        sub_rows = tuple(_read_only(np.array(values, dtype=np.int64)) for values in state["sub_basin_rows"])
        sub_columns = tuple(_read_only(np.array(values, dtype=np.int64)) for values in state["sub_basin_columns"])
        sub_weighted = tuple(_read_only(np.array(values, dtype=np.float64)) for values in state["sub_basin_weighted"])
        sub_sums = _read_only(np.array(state["sub_basin_weight_sums"], dtype=np.float64))
        if not (len(sub_rows) == len(sub_columns) == len(sub_weighted) == sub_sums.size == sub_basin_count):
            raise ValueError("The prepared sub-basin arrays do not match the sub-basin masks.")
        for s, mask in enumerate(kernels._sub_basins):
            if not sub_rows[s].shape == sub_columns[s].shape == sub_weighted[s].shape == (mask.count,):
                raise ValueError(f"The prepared arrays of sub-basin {s} do not match its mask.")
        saved = list(state["collapsed"])
        valid = tuple(placement_region.placement_indices if values is None
                      else _read_only(np.array(values, dtype=np.int64)) for values in state["valid_placements"])
        if len(saved) != storm_count or len(valid) != storm_count:
            raise ValueError("The prepared storm arrays do not match the catalog's storm count.")
        # The placement draws and the enumeration's binary searches assume each set is strictly
        # ascending, as prepare builds it; a reordered or duplicated set would bias draws silently.
        for j, placements in enumerate(valid):
            if placements.size > 1 and not bool(np.all(placements[1:] > placements[:-1])):
                raise ValueError(f"The prepared valid-placement set of storm {j} is not strictly ascending.")
        flat, offsets = cls._allocate_fields(catalog)
        collapsed_fields: list[np.ndarray] = []
        for j, storm in enumerate(catalog.storms):
            values = np.asarray(saved[j], dtype=np.float64)
            if values.shape != (storm.footprint_rows * storm.footprint_columns,):
                raise ValueError(f"The prepared collapsed field of storm {j} does not match its footprint.")
            field = flat[offsets[j]:offsets[j + 1]]
            field[:] = values
            collapsed_fields.append(_read_only(field.view()))
        collapsed = tuple(collapsed_fields)
        kernels._collapsed_flat = _read_only(flat)
        kernels._field_offsets = _read_only(offsets)
        kernels._rows, kernels._columns, kernels._weighted = rows, columns, weighted
        kernels._weight_sum = float(state["watershed_weight_sum"])
        box = tuple(int(v) for v in state["watershed_bounding_box"])
        if len(box) != 4:
            raise ValueError("The prepared bounding box must hold four integers.")
        kernels._box = box  # type: ignore[assignment]
        kernels._sub_rows, kernels._sub_columns, kernels._sub_weighted = sub_rows, sub_columns, sub_weighted
        kernels._sub_weight_sums = sub_sums
        kernels._sub_basins_outside = tuple(int(v) for v in state["sub_basins_outside_watershed"])
        kernels._collapsed = collapsed
        kernels._valid = valid
        kernels._storms_without = tuple(int(v) for v in state["storms_without_placements"])
        kernels._prepared = True
        return kernels

    def _cache_mask(self, mask: CellWeightMask) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, tuple[int, int, int, int]]:
        """Cache one mask's rows, columns and climatology-premultiplied weights, its plain weight sum and its box."""
        grid = self._catalog.grid
        cells = mask.cell_indices
        rows = _read_only(np.array(cells // grid.columns, dtype=np.int64))
        columns = _read_only(np.array(cells % grid.columns, dtype=np.int64))
        weights = mask.weights
        weight_sum = 0.0
        for i in range(weights.size):
            weight_sum += float(weights[i])
        climatology = self._catalog.climatology_adjustment
        weighted = np.array(weights, dtype=np.float64) if climatology is None else weights * climatology[cells]
        if cells.size:
            box = (int(rows.min()), int(rows.max()), int(columns.min()), int(columns.max()))
        else:
            box = (2**31 - 1, -2**31, 2**31 - 1, -2**31)
        return (rows, columns, _read_only(weighted), weight_sum, box)

    @staticmethod
    def _collapse_over_time(storm: CatalogStorm, out: np.ndarray) -> None:
        """Collapse one storm block over time into a footprint-flat float64 field, step by step in time order.

        The compiled loop sums each cell over the steps in time order from ``block[0] + 0.0``, the
        order of ``field = block[0] + 0.0; field += block[t]``, with cells spread over threads.
        """
        _compiled.collapse_over_time(storm.block.reshape(storm.steps, -1), out)

    # -- kernels ------------------------------------------------------------------------------

    def _require_prepared(self, action: str) -> None:
        """Raise ``RuntimeError`` unless ``prepare`` has run."""
        if not self._prepared:
            raise RuntimeError(f"Call prepare() before {action}.")

    def _storm(self, storm_index: int) -> int:
        """Return a storm index as an int inside the catalog, or raise ``ValueError`` naming it."""
        j = operator.index(storm_index)
        if not 0 <= j < len(self._catalog.storms):
            raise ValueError(f"storm_index must be in [0, {len(self._catalog.storms)}); got {j}.")
        return j

    def _sub_basin(self, sub_basin_index: int) -> int:
        """Return a sub-basin index as an int inside the mask list, or raise ``ValueError`` naming it."""
        s = operator.index(sub_basin_index)
        if not 0 <= s < len(self._sub_basins):
            raise ValueError(f"sub_basin_index must be in [0, {len(self._sub_basins)}); got {s}.")
        return s

    def _offsets(self, storm: CatalogStorm, storm_index: int, placement_index: int) -> tuple[int, int]:
        """Return the footprint-local row and column offsets of a placement, checking it reads inside the footprint."""
        placement = operator.index(placement_index)
        columns = self._catalog.grid.columns
        row_shift = placement // columns - self._region.anchor_row
        column_shift = placement % columns - self._region.anchor_column
        box = self._box
        if (placement < 0 or placement >= self._catalog.grid.cell_count
                or box[0] + row_shift < storm.footprint_row
                or box[1] + row_shift > storm.footprint_row + storm.footprint_rows - 1
                or box[2] + column_shift < storm.footprint_column
                or box[3] + column_shift > storm.footprint_column + storm.footprint_columns - 1):
            raise ValueError(f"placement_index {placement} is not a valid placement of catalog storm {storm_index}: "
                             "the shifted watershed reads outside the storm footprint.")
        return (row_shift - storm.footprint_row, column_shift - storm.footprint_column)

    def _local_indices(self, rows: np.ndarray, columns: np.ndarray, storm: CatalogStorm, row_offset: int,
                       column_offset: int) -> np.ndarray:
        """Return the footprint-flat indices of mask cells under a placement offset."""
        return (rows + row_offset) * storm.footprint_columns + columns + column_offset

    def basin_average_depth(self, storm_index: int, placement_index: int, multiplier: float) -> float:
        """Compute the transposed basin-average depth of one (storm, placement) pair (eq. 1).

        The multiplier times the watershed-mask-weighted, climatology-adjusted mean of the
        storm's time-collapsed field read at the placed watershed, summed sequentially in
        watershed-cell order and evaluated as ``multiplier * sum / weight_sum``.

        Parameters
        ----------
        storm_index : int
            The storm's catalog index.
        placement_index : int
            A member of ``valid_placements(storm_index)``: the flat index of the shifted anchor.
        multiplier : float
            The intensity multiplier (1 for plain transposition).

        Returns
        -------
        float
            The basin-average depth in the catalog's depth unit.

        Raises
        ------
        RuntimeError
            If the kernels are not prepared.
        ValueError
            If ``storm_index`` is outside the catalog or the placement reads outside the storm's
            footprint.
        """
        self._require_prepared("evaluating kernels")
        j = self._storm(storm_index)
        storm = self._catalog.storms[j]
        row_offset, column_offset = self._offsets(storm, j, placement_index)
        return float(_compiled.basin_average_depth(self._collapsed[j], self._weighted, self._rows, self._columns,
                                                   row_offset, column_offset, storm.footprint_columns,
                                                   float(multiplier), self._weight_sum))

    def enumerate_basin_average_depths(self, storm_index: int, multiplier: float = 1.0) -> np.ndarray:
        """Enumerate the basin-average depths of every valid placement of one storm.

        Each value is bit-identical to ``basin_average_depth`` at that placement: the compiled
        gather forms the products in watershed-cell order and sums them sequentially from a zero
        accumulator, with independent placements spread over threads and no
        products array allocated.

        Parameters
        ----------
        storm_index : int
            The storm's catalog index.
        multiplier : float, default 1.0
            The intensity multiplier applied to every placement.

        Returns
        -------
        numpy.ndarray
            The float64 depths, parallel to ``valid_placements(storm_index)``.

        Raises
        ------
        RuntimeError
            If the kernels are not prepared.
        ValueError
            If ``storm_index`` is outside the catalog.
        """
        self._require_prepared("evaluating kernels")
        j = self._storm(storm_index)
        storm = self._catalog.storms[j]
        placements = self._valid[j]
        factor = float(multiplier)
        depths = np.empty(placements.size, dtype=np.float64)
        if placements.size == 0:
            return depths
        columns = self._catalog.grid.columns
        row_offsets = placements // columns - self._region.anchor_row - storm.footprint_row
        column_offsets = placements % columns - self._region.anchor_column - storm.footprint_column
        _compiled.basin_average_depths(self._collapsed[j], self._weighted, self._rows, self._columns, row_offsets,
                                       column_offsets, storm.footprint_columns, factor, self._weight_sum, depths)
        return depths

    def basin_average_depths_at(self, storm_index: int, placement_indices: np.ndarray,
                                multiplier: float = 1.0) -> np.ndarray:
        """Evaluate the basin-average depths of one storm at chosen valid placements.

        Each value is bit-identical to ``basin_average_depth`` at that placement (the same
        compiled sequential gather), so a batch of sampled events costs one gather per event
        instead of a sweep over the storm's whole placement set.

        Parameters
        ----------
        storm_index : int
            The storm's catalog index.
        placement_indices : array_like
            Members of ``valid_placements(storm_index)``, in any order, repeats allowed.
        multiplier : float, default 1.0
            The intensity multiplier applied to every value.

        Returns
        -------
        numpy.ndarray
            The float64 depths, parallel to ``placement_indices``.

        Raises
        ------
        RuntimeError
            If the kernels are not prepared.
        ValueError
            If ``storm_index`` is outside the catalog or a placement is not a valid placement of
            the storm.
        """
        self._require_prepared("evaluating kernels")
        j = self._storm(storm_index)
        storm = self._catalog.storms[j]
        placements = np.asarray(placement_indices, dtype=np.int64).ravel()
        valid = self._valid[j]
        positions = np.searchsorted(valid, placements)
        if placements.size and (valid.size == 0 or bool(np.any(positions >= valid.size))
                                or bool(np.any(valid[np.minimum(positions, valid.size - 1)] != placements))):
            raise ValueError(f"an event placement is not a valid placement of catalog storm {j}.")
        columns = self._catalog.grid.columns
        row_offsets = placements // columns - self._region.anchor_row - storm.footprint_row
        column_offsets = placements % columns - self._region.anchor_column - storm.footprint_column
        depths = np.empty(placements.size, dtype=np.float64)
        _compiled.basin_average_depths(self._collapsed[j], self._weighted, self._rows, self._columns, row_offsets,
                                       column_offsets, storm.footprint_columns, float(multiplier), self._weight_sum,
                                       depths)
        return depths

    def placement_offsets(self, storm_index: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the footprint-local row and column offsets of every valid placement of one storm.

        Parameters
        ----------
        storm_index : int
            The storm's catalog index.

        Returns
        -------
        tuple of numpy.ndarray
            The int64 row and column offsets, parallel to ``valid_placements(storm_index)``: a
            watershed cell at ``(r, c)`` reads the storm's footprint at ``(r + row, c + column)``.

        Raises
        ------
        RuntimeError
            If the kernels are not prepared.
        ValueError
            If ``storm_index`` is outside the catalog.
        """
        self._require_prepared("evaluating kernels")
        j = self._storm(storm_index)
        storm = self._catalog.storms[j]
        placements = self._valid[j]
        columns = self._catalog.grid.columns
        return (placements // columns - self._region.anchor_row - storm.footprint_row,
                placements % columns - self._region.anchor_column - storm.footprint_column)

    def _hyetograph_sums(self, rows: np.ndarray, columns: np.ndarray, weighted: np.ndarray, storm: CatalogStorm,
                         row_offset: int, column_offset: int) -> np.ndarray:
        """Return, per step, the weighted sum over mask cells of the block at a placement offset."""
        local = self._local_indices(rows, columns, storm, row_offset, column_offset)
        block = storm.block.reshape(storm.steps, -1)
        products = weighted[None, :] * block[:, local]
        return _sequential_row_sums(products)

    def write_basin_average_hyetograph(self, storm_index: int, placement_index: int, destination: np.ndarray) -> None:
        """Write the full-watershed basin-average hyetograph of a pair into a caller buffer.

        Each step is the watershed-weighted, climatology-adjusted mean of the block step at the
        placed watershed, accumulated cell by cell and divided by the watershed weight sum;
        every index past the storm's steps is zeroed. This is the series the peak-duration
        metric of the depth table reads.

        Parameters
        ----------
        storm_index : int
            The storm's catalog index.
        placement_index : int
            A member of ``valid_placements(storm_index)``.
        destination : numpy.ndarray
            A writable float64 buffer at least as long as the storm's step count; every index is
            written.

        Raises
        ------
        RuntimeError
            If the kernels are not prepared.
        TypeError
            If ``destination`` is not a writable one-dimensional float64 array.
        ValueError
            If the buffer is shorter than the storm or the placement reads outside the footprint.
        """
        self._require_prepared("evaluating kernels")
        j = self._storm(storm_index)
        storm = self._catalog.storms[j]
        buffer = self._check_buffer(destination)
        if buffer.size < storm.steps:
            raise ValueError(f"destination (length {buffer.size}) does not cover the storm's {storm.steps} steps.")
        row_offset, column_offset = self._offsets(storm, j, placement_index)
        sums = self._hyetograph_sums(self._rows, self._columns, self._weighted, storm, row_offset, column_offset)
        buffer[:] = 0.0
        buffer[:storm.steps] = sums / self._weight_sum

    def write_transposed_hyetograph(self, storm_index: int, placement_index: int, sub_basin_index: int,
                                    multiplier: float, destination: np.ndarray, destination_step_offset: int = 0) -> None:
        """Write the transposed per-sub-basin mean-areal-precipitation hyetograph (eq. 2) into a caller buffer.

        Every index of the buffer is written: zeros up to the offset, the storm's steps at
        ``[offset, offset + steps)``, zeros after. Each step accumulates the sub-basin's
        climatology-premultiplied weights times the block cell by cell, then multiplies by
        ``multiplier / sub_basin_weight_sum``.

        Parameters
        ----------
        storm_index : int
            The storm's catalog index.
        placement_index : int
            A member of ``valid_placements(storm_index)``.
        sub_basin_index : int
            The sub-basin mask's index in ``sub_basin_masks``.
        multiplier : float
            The intensity multiplier.
        destination : numpy.ndarray
            A writable float64 buffer; ``offset + steps`` must fit inside it.
        destination_step_offset : int, default 0
            The first destination index of the storm block (0 places the storm at the window start).

        Raises
        ------
        RuntimeError
            If the kernels are not prepared.
        TypeError
            If ``destination`` is not a writable one-dimensional float64 array.
        ValueError
            If the offset is negative, the block does not fit, the sub-basin index is out of
            range or names a sub-basin outside the watershed's bounding box (whose cells could
            read outside the footprint), or the placement reads outside the footprint.
        """
        self._require_prepared("evaluating kernels")
        j = self._storm(storm_index)
        storm = self._catalog.storms[j]
        buffer = self._check_buffer(destination)
        offset = operator.index(destination_step_offset)
        if offset < 0:
            raise ValueError(f"destination_step_offset cannot be negative; got {offset}.")
        if buffer.size < offset + storm.steps:
            raise ValueError(f"The destination length ({buffer.size}) must be at least the offset ({offset}) plus the "
                             f"storm's step count ({storm.steps}).")
        s = self._sub_basin(sub_basin_index)
        if s in self._sub_basins_outside:
            raise ValueError(f"sub_basin_index {s} names a sub-basin outside the watershed's covered-cell bounding "
                             "box; sub-basins must partition the watershed (see validate()).")
        row_offset, column_offset = self._offsets(storm, j, placement_index)
        sums = self._hyetograph_sums(self._sub_rows[s], self._sub_columns[s], self._sub_weighted[s], storm,
                                     row_offset, column_offset)
        scale = float(multiplier) / float(self._sub_weight_sums[s])
        buffer[:] = 0.0
        buffer[offset:offset + storm.steps] = sums * scale

    @staticmethod
    def _check_buffer(destination: object) -> np.ndarray:
        """Return a destination buffer after checking it is a writable one-dimensional float64 array."""
        if not isinstance(destination, np.ndarray):
            raise TypeError(f"destination must be a numpy.ndarray; got {type(destination).__name__}.")
        if destination.ndim != 1 or destination.dtype != np.float64:
            raise TypeError(f"destination must be a one-dimensional float64 array; got shape {destination.shape} "
                            f"and dtype {destination.dtype}.")
        if not destination.flags.writeable:
            raise TypeError("destination must be writable.")
        return destination

    def basin_average_hyetograph(self, storm_index: int, placement_index: int) -> np.ndarray:
        """Return the basin-average hyetograph of a pair as a new array of the storm's steps.

        Parameters
        ----------
        storm_index : int
            The storm's catalog index.
        placement_index : int
            A member of ``valid_placements(storm_index)``.

        Returns
        -------
        numpy.ndarray
            The float64 series, bit-identical to ``write_basin_average_hyetograph``.
        """
        self._require_prepared("evaluating kernels")
        storm = self._catalog.storms[self._storm(storm_index)]
        buffer = np.zeros(storm.steps, dtype=np.float64)
        self.write_basin_average_hyetograph(storm_index, placement_index, buffer)
        return buffer

    def transposed_hyetograph(self, storm_index: int, placement_index: int, sub_basin_index: int,
                              multiplier: float = 1.0) -> np.ndarray:
        """Return the transposed sub-basin hyetograph of a pair as a new array of the storm's steps.

        Parameters
        ----------
        storm_index : int
            The storm's catalog index.
        placement_index : int
            A member of ``valid_placements(storm_index)``.
        sub_basin_index : int
            The sub-basin mask's index in ``sub_basin_masks``.
        multiplier : float, default 1.0
            The intensity multiplier.

        Returns
        -------
        numpy.ndarray
            The float64 series, bit-identical to ``write_transposed_hyetograph`` at offset 0.
        """
        self._require_prepared("evaluating kernels")
        storm = self._catalog.storms[self._storm(storm_index)]
        buffer = np.zeros(storm.steps, dtype=np.float64)
        self.write_transposed_hyetograph(storm_index, placement_index, sub_basin_index, multiplier, buffer)
        return buffer

    def __repr__(self) -> str:
        """Return a short description: storms, watershed cells, placements, sub-basins, preparation."""
        return (f"ResponseKernels(storms={len(self._catalog.storms)}, watershed_cells={self._watershed.count}, "
                f"placements={self._region.count}, sub_basins={len(self._sub_basins)}, prepared={self._prepared})")
