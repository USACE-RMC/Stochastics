"""The exact SST rainfall measure at every sub-basin and gage scale, for any normal grid, by FFT correlation.

The SST rainfall of a (storm j, placement d) pair at a mask with cell weights w is, on a catalog normalized by a grid
A (``stochastics.normalization``, destination over source)::

    depth(j, d) = sum_c w(c) A(c) F_j(c + d) / sum_c w(c),   F_j = T_j / A,

T_j the storm's total field over the recipe's critical duration (``SstRecipe.critical_duration_hours``). That is a correlation of
F_j with the kernel w A, so one FFT per storm gives the depth of every placement at a scale, and the 43 sub-basin surfaces give
every nested gage scale by their weight sums. The basin is measured on its own watershed mask, never as the sub-basins' mean: the
catalog is built for the basin average, and each sub-basin's curve against its record tests whether that catalog carries to the
sub-basins. The study's steps need no normalized catalog blob: each normal grid is one more pass over the storms, and the depth grid
carries no sampling. A program that reads storms from the blob itself (a routing model) reads the record as found, so it takes the
``normalized_catalog`` step's blob, which holds the storms this measure reads: patched, then divided by the grid.

**Critical duration.** A catalog whose storms are no longer than the critical duration measures each storm by its whole block:
T_j is the stored total field (``WholeBlocks``). A catalog of longer blocks, such as storm groups whose rain peaks at different
hours at different placements, measures each pair as ``TranspositionDepthTable.create`` does at a critical duration (``CriticalWindows``): the pair's window is the start s*(j, d) whose window of the critical duration holds the deepest basin
depth at that placement, the earliest of tied windows (``RainfallDurationMetrics.FindPeak`` on the basin hyetograph), and every
quantity of the pair, at every scale and cell, reads T_j,s*, the total of that one window. The window totals come from the block
by a running sum, the basin depth of every window at every placement from one batched FFT correlation over the box the
placements reach, and the chosen windows' sub-basin depths from the watershed cells gathered at each placement's shift and
multiplied by the (cells x sub-basins) weights w A / sum w: the same sum as the correlation, term by term. The FFT rounds the
depths at about 1e-15 of their size, so windows whose basin depths at a placement differ by less than ``TIE_RELATIVE`` times the
storm's deepest window depth tie, and the earliest wins, as an exact running sum keeps windows tied that differ only
by dry hours.

Phases, under the study's work folder (the tables are ``tables.py``'s):

``totals``   the whole-block total field of every catalog storm (``storm_totals.npy``, storms x rows x columns), read once,
             and each storm's hourly screen (``storm_quality.npy``: largest hourly cell depth, cell-hours above
             ``HOURLY_FLAG_IN``), the AORC speckle check. A catalog of longer storms keeps these whole-block totals for the steps
             that read them; its measure reads the blocks, with the QA/QC patch (``qaqc_patch.npz``) for a corrected variant.
``measure``  one variant (``source``, or the name of a grid under the study's normal grids): the basin pass, which
             enumerates the basin depths, fits the variant's seasonal storm weight and G6 rate, then the scale pass, which reduces every pair exactly:
             - ``counts``: pairs per depth bin of ``BIN_IN``, per scale and source-distance group; the masses are
               exact and the strict survival is exact at every bin edge;
             - ``months``: the mass above ``MONTH_DEPTHS_IN`` per storm month and scale;
             - ``moments``: second moments and depth ratios of the sub-basin depths given a basin depth above
               ``BASIN_GIVEN_IN``, the event-level spatial structure;
             - ``storm_max``: each storm's largest depth at each scale, and ``cell_max``: the largest depth any pair puts on
               each watershed cell over the critical duration (with windows, the cell's depth in the pair's own window, the
               basin's deepest, not the cell's own deepest window);
             - ``year_max``: annual maxima of the recipe's seeded Poisson years (``sampling.rainfall``, ``SYNTHETIC_YEARS``
               at seed ``SEED`` by default), the only sampled product (the joint annual maxima have no exact form), for the
               intersite correlation of annual maxima.
             With windows it also writes each pair's window start, ``<variant>[-qc]-windows.npy`` (storms x placements),
             which ``points``, ``timing`` and ``scale_depths`` read. The rate is the calibrated one, a fixed one
             (``-l<rate>``), or the counted one (``-counted``, ``counted_rates``).
``points``   one variant's exact depth bins at every watershed cell, under the exposure law (``<variant>-points.npz``), the point
             frequency of the areal reduction factors; with windows, each cell's depth in each pair's window.
``timing``   each storm's hourly basin hyetograph at its deepest placement and at the median-depth placement; with windows,
             the hours of the placement's window.

"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import numpy as np

from stochastics.study.sst_steps.common import (
    HOURS,
    NO_PROGRESS,
    Offset,
    catalog_blocks,
    catalog_duration_check,
    day_of_year,
    fit_tilt,
    harmonics,
    read_commented_csv,
    resolved_grid,
    stored_grid,
    weibull_anchor_depths,
)
from stochastics.study.sst_steps.geometry import WHOLE_BASIN
from stochastics.study.sst_study import BASIN_SCALE, SUBBASIN_MEAN, SstStudy

__all__ = ["AORC_GRIDS", "BASIN_GIVEN_IN", "BINS", "BIN_IN", "CELL_CHUNK_VALUES", "COUNTED", "HOURLY_FLAG_IN", "MONTH_DEPTHS_IN",
           "NEAR_KM", "QAQC_PATCH", "SEED", "SENSITIVITY_RATE", "STORM_WINDOWS", "SYNTHETIC_YEARS", "CriticalWindows", "WholeBlocks", "anchor_series", "choose_windows",
           "correlate", "correlation_spectrum", "count_law_rates", "critical_steps", "depth_bins", "depth_spectra", "draw_years", "fit_weights_and_rates", "fixed_rates", "geometry",
           "inverse_rows", "law_rate_factors", "load_grid", "load_normal", "load_windows", "measure_variants", "pair_measure", "phase_measure", "phase_points",
           "phase_timing", "phase_totals", "point_grids", "qaqc_patches", "run", "run_totals", "scale_depths", "scale_matrix", "scale_table",
           "scatter_max", "sensitivity_variant", "storm_groups", "storm_laws", "survival_at_edges", "variant_parts", "weights_over_mass_above", "window_totals", "windows_path"]

SENSITIVITY_RATE = 10.0
"""The fixed rate of the sensitivity variant, RainyDay's and stormhub's default."""

AORC_GRIDS = ("aorc-2", "aorc-10", "aorc-mean")
"""The AORC grids, each with the odd and even years' grids of the stability test."""

BIN_IN = 0.005
"""The depth bin; the survival is exact at its edges."""

BINS = 16000
"""Depth bins, to 80 in (a deeper pair raises)."""

MONTH_DEPTHS_IN = (1.0, 2.0, 3.0, 4.0, 5.0)
"""The depth classes of the monthly masses (``storm_climatology.THRESHOLDS_IN``)."""

BASIN_GIVEN_IN = (0.0, 1.0, 2.0, 3.0)
"""The basin-depth conditions of the event moments."""

NEAR_KM = 300.0
"""The source-distance split of the storm groups: sourced within it, or beyond it."""

HOURLY_FLAG_IN = 8.0
"""The hourly cell depth the screen counts (about the largest hourly rain ever gauged in the region)."""

SYNTHETIC_YEARS = 20000
SEED = 20261030
"""The defaults of ``sampling.rainfall.years`` and ``sampling.rainfall.seed``; a run reads its recipe's."""

COUNTED_ABOVE_IN = 2.0
"""The basin depth above which the record's storms are counted for the counted rate (``tables.COUNT_BINS_IN``' first edge)."""

COUNTED = "counted"
"""The suffix of a measure at the counted rate."""

TIE_RELATIVE = 1e-9
"""Windows whose basin depths at a placement differ by less than this share of the storm's deepest window depth tie (the FFT
rounds at about 1e-15 of it); the earliest of tied windows wins."""

CELL_CHUNK_VALUES = 1 << 22
"""Values gathered at a time on the window path (watershed cells x placements), 32 MB of float64 and as much of indices."""

QAQC_PATCH = "qaqc_patch.npz"
"""The QA/QC step's patch in the work folder: the cell-hours it corrected and the values it wrote."""

STORM_WINDOWS = "storm_windows.npy"
"""The deepest window start of each storm longer than the critical duration, in the work folder: the window its total field holds."""


def correlation_spectrum(kernels: np.ndarray, shape: tuple[int, int]):
    """Return the padded size and the conjugated kernel spectra of ``(n, rows, columns)`` kernels.

    Parameters
    ----------
    kernels : numpy.ndarray
        The ``(n, rows, columns)`` kernels, or one ``(rows, columns)`` kernel.
    shape : tuple of int
        The grid's ``(rows, columns)``; each axis is padded to a fast FFT length of at least twice its size.

    Returns
    -------
    tuple
        The padded ``(rows, columns)`` and the conjugated real FFT of each kernel at that size.
    """
    from scipy import fft

    pad = (fft.next_fast_len(2 * shape[0], real=True), fft.next_fast_len(2 * shape[1], real=True))
    return pad, np.conj(fft.rfft2(kernels, s=pad, axes=(-2, -1), workers=-1))


def inverse_rows(product: np.ndarray, pad: tuple[int, int], rows: np.ndarray) -> np.ndarray:
    """Return ``irfft2(product, s=pad)[..., rows, :]``, transforming back only the rows read.

    ``irfft2`` transforms every column unscaled, then every row unscaled, then scales by ``1 / (rows x columns)``; taking only the
    rows read after the column transforms is the same arithmetic on the same values, so the same bits. This rests on how SciPy's
    transforms are composed, not on their documentation, so ``test_the_rows_read_back_equal_irfft2`` and the frozen
    ``correlate`` of ``measure_before.py`` pin it on dense, sparse and dry fields.

    Parameters
    ----------
    product : numpy.ndarray
        The half spectra to transform back, the last two axes ``(pad[0], pad[1] // 2 + 1)``.
    pad : tuple of int
        The padded ``(rows, columns)`` of the transform.
    rows : numpy.ndarray
        The rows to keep, in the padded grid.

    Returns
    -------
    numpy.ndarray
        The real values of the rows kept, ``(..., len(rows), pad[1])``.
    """
    from scipy import fft

    columns = fft.ifft(product, axis=-2, norm="forward", workers=-1)[..., rows, :]
    return fft.irfft(columns, n=pad[1], axis=-1, norm="forward", workers=-1) * (1.0 / (pad[0] * pad[1]))


def correlate(field: np.ndarray, spectra: np.ndarray, pad: tuple[int, int], row_shift: np.ndarray,
              column_shift: np.ndarray) -> np.ndarray:
    """Return ``sum_c k(c) field(c + d)`` per kernel at each shift, ``(n, placements)``, rounding noise clipped at 0.

    Parameters
    ----------
    field : numpy.ndarray
        The ``(rows, columns)`` field.
    spectra : numpy.ndarray
        The conjugated kernel spectra (``correlation_spectrum``).
    pad : tuple of int
        The padded size of the spectra.
    row_shift, column_shift : numpy.ndarray
        The placement shifts d, in cells.

    Returns
    -------
    numpy.ndarray
        Each kernel's weighted sum of the field at each placement, never negative.
    """
    from scipy import fft

    rows, at = np.unique(row_shift % pad[0], return_inverse=True)
    surfaces = inverse_rows(fft.rfft2(field, s=pad, workers=-1) * spectra, pad, rows)
    return np.maximum(surfaces[:, at, column_shift % pad[1]], 0.0)


def depth_bins(depths: np.ndarray, bin_in: float = BIN_IN, bins: int = BINS) -> np.ndarray:
    """Return each depth's bin: 0 for dry, ``i + 1`` for the half-open interval (edge i, edge i + 1].

    Parameters
    ----------
    depths : numpy.ndarray
        The depths, in.
    bin_in : float, optional
        The bin width, in; ``BIN_IN`` by default.
    bins : int, optional
        The bins above dry; ``BINS`` by default.

    Returns
    -------
    numpy.ndarray
        The int64 bin of each depth, in the shape of ``depths``.

    Raises
    ------
    ValueError
        If a depth is deeper than the bins hold.
    """
    index = np.ceil(depths / bin_in).astype(np.int64)
    if index.max(initial=0) > bins:
        raise ValueError(f"A depth of {depths.max()} exceeds the {bins * bin_in} in the bins hold.")
    return index


def survival_at_edges(mass: np.ndarray) -> np.ndarray:
    """Return the strict survival at edges 0, 1, ... from bin masses laid out by ``depth_bins`` (last axis).

    Parameters
    ----------
    mass : numpy.ndarray
        The mass of each bin on the last axis, bin 0 dry.

    Returns
    -------
    numpy.ndarray
        The mass deeper than each edge, one fewer than the bins on the last axis.
    """
    return np.cumsum(mass[..., :0:-1], axis=-1)[..., ::-1]


def _read_sampling_map(path):
    """Return the sampling map at ``path`` (``stochastics.gridded.mirror.extract.read_sampling_map``)."""
    from stochastics.gridded.mirror.extract import read_sampling_map

    return read_sampling_map(path)


def _sampling_map_grid(study: SstStudy):
    """Return the catalog grid a study's sampling map lays, and its sampling map; FileNotFoundError when the study has neither."""
    from stochastics.gridded.assemble import covering_grid
    from stochastics.gridded.mirror.extract import SHG_CELL_SIZE

    if study.sampling_map is None or not Path(study.sampling_map).exists():
        raise FileNotFoundError(f"Study {study.name}: no catalog at {study.catalog} and no sampling map to lay the catalog grid; build the "
                                "catalog first or give the study its sampling_map.")
    sampling = _read_sampling_map(study.sampling_map)
    grid, _ = covering_grid([sampling.extent], SHG_CELL_SIZE)
    return grid, sampling


def catalog_grid(study: SstStudy):
    """Return the catalog grid and its data cells: the catalog's own, or, before the catalog exists, those its sampling map lays.

    A catalog built through a sampling map (``stochastics gridded catalog`` or ``pot_build``) is written on the grid that covers the map's
    4-km SHG extent (``gridded.assemble.covering_grid``), its data cells those that sample the domain, so the steps that run before the
    catalog exists (the masks, the record, the normal grids, the POT record and threshold) lay their arrays on the catalog's grid.

    Parameters
    ----------
    study : SstStudy
        The study: its ``catalog`` when it exists, otherwise its ``sampling_map``.

    Returns
    -------
    tuple
        The ``stochastics.geometry.grid.Grid`` and a boolean array of its shape, True on a cell that holds data.

    Raises
    ------
    FileNotFoundError
        If the study has neither a catalog nor a sampling map.
    """
    if Path(study.catalog).exists() and Path(study.catalog).stat().st_size:
        header, grid = load_grid(study)
        span = header.data_valid
        if span is None:  # a blob written before the data mask: every cell holds data
            return grid, np.ones((grid.rows, grid.columns), dtype=bool)
        valid = np.fromfile(study.catalog, dtype="<f8", count=span.count, offset=header.payload_offset + span.offset).reshape(grid.rows, grid.columns) != 0.0
        return grid, valid
    grid, sampling = _sampling_map_grid(study)
    return grid, (np.asarray(sampling.source_index) >= 0).reshape(grid.rows, grid.columns)


def load_grid(study: SstStudy):
    """Return the catalog header and its Stochastics grid; before the catalog exists, no header and the grid its sampling map lays.

    Parameters
    ----------
    study : SstStudy
        The study, whose ``catalog`` is the storm catalog blob, or whose ``sampling_map`` lays the grid it will be written on.

    Returns
    -------
    tuple
        The blob header, or None before the catalog exists, and the ``stochastics.geometry.grid.Grid``.

    Raises
    ------
    FileNotFoundError
        If the study has neither a catalog nor a sampling map.
    """
    from stochastics.catalog.blob import read_blob_header
    from stochastics.geometry.grid import Grid

    if not Path(study.catalog).exists() or not Path(study.catalog).stat().st_size:
        return None, _sampling_map_grid(study)[0]
    header = read_blob_header(study.catalog)
    g = header.grid
    return header, Grid(g.origin_x, g.origin_y, g.cell_width, g.cell_height, g.rows, g.columns, g.crs_token)


def scale_table(study: SstStudy) -> tuple[list[str], dict[str, list[str]]]:
    """Return the gage scale names and their members from ``scales.csv`` (the whole basin is the element ``BA``).

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    tuple
        The scale names in table order, and each scale's member sub-basins.
    """
    members: dict[str, list[str]] = {}
    for row in read_commented_csv(study.scales_csv):
        members.setdefault(row["scale"], []).append(row["subbasin"])
    return list(members), members


def phase_totals(study: SstStudy, progress=NO_PROGRESS) -> int:
    """Sum every storm's hourly block once and store its total field.

    The total is the whole block, or for a storm longer than the critical duration its deepest window, the window whose basin depth
    at some placement is the storm's deepest (the earliest of tied windows). The steps that read the totals (QA/QC, ERL,
    meteorology, the ceiling) then see a storm group as its deepest critical-duration window; the window starts are written to
    ``STORM_WINDOWS`` for QA/QC to total its corrected blocks the same way. Each storm's hourly screen, its largest hourly cell
    depth and its cell-hours above ``HOURLY_FLAG_IN``, goes to ``storm_quality.npy``.

    Parameters
    ----------
    study : SstStudy
        The study; the totals go to ``study.totals``.
    progress : Progress, optional
        Counts the catalog's storms.

    Returns
    -------
    int
        0.

    Raises
    ------
    RuntimeError
        If a storm holds a non-finite cell.
    """
    header, grid = load_grid(study)
    study.work.mkdir(parents=True, exist_ok=True)
    temporary = study.work / "storm_totals.tmp.npy"
    stack = np.lib.format.open_memmap(temporary, "w+", np.float64, (len(header.storms), grid.rows, grid.columns))
    quality = np.zeros((len(header.storms), 2))
    steps = critical_steps(header.storms, study.recipe.critical_duration_hours)
    pairs = starts = None
    if steps is not None:
        _names, subs, row_shift, column_shift = geometry(study, grid)
        pairs = CriticalWindows(study, grid, subs, None, False, row_shift, column_shift, steps)
        starts = np.zeros(len(header.storms), dtype=np.int64)
    for j, _storm, block in catalog_blocks(study.catalog):
        if not np.isfinite(block).all():
            raise RuntimeError(f"Storm {j} holds a non-finite cell.")
        if pairs is None:
            stack[j] = block.sum(axis=0, dtype=np.float64)
        else:
            deepest = pairs.basin_depths(pairs.fields(block)).max(axis=1)
            starts[j] = int(np.argmax(deepest >= deepest.max() - TIE_RELATIVE * float(deepest.max(initial=0.0))))
            stack[j] = window_totals(block, steps)[starts[j]]
        quality[j] = float(block.max()), int((block > HOURLY_FLAG_IN).sum())
        progress.count(j + 1, len(header.storms))
    stack.flush()
    del stack
    temporary.replace(study.totals)
    np.save(study.work / "storm_quality.npy", quality)
    if starts is not None:
        np.save(study.work / STORM_WINDOWS, starts)
    return 0


def geometry(study: SstStudy, grid):
    """Return the sub-basin names, the masks, and the placement shifts.

    ``subs`` holds each sub-basin's cells and weights, in ``names`` order, then, for masks with sub-basins, the watershed's own:
    ``subs[-1]`` is always the basin's mask, since a basin-only study's one mask, ``Whole basin``, is its watershed.

    Parameters
    ----------
    study : SstStudy
        The study, whose ``geometry`` file holds the masks.
    grid : Grid
        The catalog grid.

    Returns
    -------
    tuple
        ``(names, subs, row_shift, column_shift)``: the sub-basin names, each mask's flat cells and weights, and each valid
        placement's row and column shift, in cells: a grown domain's own placements where the masks file holds them, otherwise the
        valid placements of the watershed in the domain mask.
    """
    from stochastics.geometry import valid_placements
    from stochastics.geometry.mask import CellWeightMask

    data = np.load(study.geometry)

    def mask(key):
        return CellWeightMask(grid, data[f"{key}_cells"], data[f"{key}_weights"], float(data[f"{key}_area"][0]))

    names = [str(n) for n in data["names"]]
    if "placement_rows" in data:  # a grown domain's own placements (geometry, domain.catalog_placements)
        rows, columns = data["placement_rows"].astype(np.int64), data["placement_columns"].astype(np.int64)
    else:
        region = valid_placements(mask("region_watershed"), mask("domain"))
        rows = region.placement_indices // grid.columns - region.anchor_row
        columns = region.placement_indices % grid.columns - region.anchor_column
    subs = [(data[f"sub{i}_cells"].astype(np.int64), data[f"sub{i}_weights"].astype(float)) for i in range(len(names))]
    if names != [WHOLE_BASIN]:
        subs.append((data["watershed_cells"].astype(np.int64), data["watershed_weights"].astype(float)))
    return names, subs, rows, columns


def load_normal(study: SstStudy, variant: str, shape: tuple[int, int]) -> np.ndarray | None:
    """Return a variant's normal grid (None for the source catalog).

    Parameters
    ----------
    study : SstStudy
        The study, whose ``normals`` folder holds ``<variant>.npz``.
    variant : str
        The normal grid's name, ``source`` for the catalog as found.
    shape : tuple of int
        The catalog grid's ``(rows, columns)``.

    Returns
    -------
    numpy.ndarray or None
        The grid's values, None for ``source``.

    Raises
    ------
    ValueError
        If the grid is not ``shape`` or holds a value that is not positive and finite.
    """
    if variant == "source":
        return None
    values = np.load(study.normals / f"{variant}.npz")["values"].astype(float)
    if values.shape != shape or not (np.isfinite(values).all() and values.min() > 0):
        raise ValueError(f"The normal grid {variant} must be positive and finite on {shape}.")
    return values


def scale_matrix(names: list[str], subs: list, scales: dict[str, list[str]]) -> tuple[np.ndarray, list[str]]:
    """Return the weight matrix from mask depths to scale depths: each sub-basin, then each gage scale, then the litmus.

    The basin ``BA`` reads its own mask, ``subs[-1]``; every other gage scale is the weighted mean of its member sub-basins. Masks with
    sub-basins add ``SUBBASIN_MEAN``, the weighted mean of them all, the litmus the report draws beside the basin.

    Parameters
    ----------
    names : list of str
        The sub-basin names (``geometry``).
    subs : list of tuple
        Each mask's cells and weights, the basin's last (``geometry``).
    scales : dict
        Each gage scale's member sub-basins (``scale_table``).

    Returns
    -------
    tuple
        The ``(scales, masks)`` weight matrix and the label of each of its rows.
    """
    weight = np.array([w.sum() for _, w in subs])
    index = {n: i for i, n in enumerate(names)}
    rows = [np.eye(len(names), len(subs))]
    for scale, members in scales.items():
        row = np.zeros(len(subs))
        if scale == BASIN_SCALE:
            row[-1] = 1.0
        else:
            positions = [index[m] for m in members]
            row[positions] = weight[positions] / weight[positions].sum()
        rows.append(row[None])
    litmus = [SUBBASIN_MEAN] if len(subs) > len(names) else []
    if litmus:
        row = np.zeros(len(subs))
        row[:len(names)] = weight[:len(names)] / weight[:len(names)].sum()
        rows.append(row[None])
    return np.vstack(rows), names + list(scales) + litmus


def storm_groups(best: np.ndarray, row_shift: np.ndarray, column_shift: np.ndarray, cell_km: float) -> tuple[np.ndarray, np.ndarray]:
    """Return each storm's source distance and group: 0 within ``NEAR_KM``, else 1.

    A storm's source is its deepest basin placement, the shift ``best``: the blob's ``source_row`` and ``source_column``
    do not locate a storm's rain (54 storms share one cell, and Harvey's reads 6.9 in where its rain makes 27 in).

    Parameters
    ----------
    best : numpy.ndarray
        Each storm's deepest basin placement, an index into the shifts.
    row_shift, column_shift : numpy.ndarray
        The placement shifts, in cells.
    cell_km : float
        The cell size, km.

    Returns
    -------
    tuple of numpy.ndarray
        Each storm's source distance, km, and its group.
    """
    distance = np.hypot(row_shift[best], column_shift[best]) * cell_km
    return distance, (distance > NEAR_KM).astype(np.int64)


def storm_laws(exposure: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]:
    """Return the storm masses of each law from the storms' exposure rates and seasonal weights.

    Parameters
    ----------
    exposure : numpy.ndarray
        Each storm's exposure rate, one over its exposure years.
    weights : numpy.ndarray
        Each storm's seasonal weight.

    Returns
    -------
    dict
        ``exposure``: the masses in proportion to the exposure rates; ``seasonal``: to the rates times the weights. Each sums to one.
    """
    return {"exposure": exposure / exposure.sum(), "seasonal": exposure * weights / np.sum(exposure * weights)}


def weights_over_mass_above(exposure: np.ndarray, raw: np.ndarray, above: np.ndarray) -> np.ndarray:
    """Return seasonal storm weights normalized over the mass above a depth, so the tilt moves season but not the rate above it.

    The weights are ``raw`` scaled so that ``sum a_j w_j u_j = sum a_j u_j``, ``a_j`` a storm's exposure rate and ``u_j`` its share of
    placements deeper than the depth. Normalized over the total mass instead (``sum a w = sum a``), the tilt moves the mass above the depth,
    and a counted or fixed rate then moves the rate above it by the same factor. Either normalization gives the same storm law; only the
    rate the weights carry moves (``law_rate_factors``).

    Parameters
    ----------
    exposure : numpy.ndarray
        Each storm's exposure rate, one over its exposure years.
    raw : numpy.ndarray
        Each storm's unnormalized seasonal weight, positive.
    above : numpy.ndarray
        Each storm's share of placements deeper than the depth.

    Returns
    -------
    numpy.ndarray
        The weights.

    Raises
    ------
    ValueError
        If no storm has mass above the depth.
    """
    mass = float(np.sum(exposure * above))
    if not mass > 0.0:
        raise ValueError("No storm of the catalog has a placement above the depth the seasonal weights are normalized over.")
    return raw * (mass / float(np.sum(exposure * raw * above)))


def law_rate_factors(exposure: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """Return the factor each storm law multiplies a counted or fixed rate by, so every law has the same rate above the matched depth.

    A rate counted on the catalog's storms is a rate of the exposure masses. The seasonal law's storms carry the weights
    ``weights_over_mass_above`` gives, whose total ``sum a w`` is not ``sum a``; with the law's masses summing to one, its rate is the
    counted rate times ``sum a w / sum a``, and its rate above the depth is then the exposure law's exactly.

    Parameters
    ----------
    exposure : numpy.ndarray
        Each storm's exposure rate.
    weights : numpy.ndarray
        Each storm's seasonal weight, normalized over the mass above the depth.

    Returns
    -------
    dict
        ``exposure``: 1; ``seasonal``: ``sum a w / sum a``.
    """
    return {"exposure": 1.0, "seasonal": float(np.sum(exposure * weights) / exposure.sum())}


def fixed_rates(fit: dict, rate: float) -> dict[str, float]:
    """Return each storm law's rate for a fixed or counted catalog rate: the rate times the law's factor (``law_rate_factors``).

    Parameters
    ----------
    fit : dict
        ``fit_weights_and_rates``'s result, or any dict with ``laws``; its ``rate_factors`` are read, a law without one taking 1.
    rate : float
        The fixed rate, storms a year.

    Returns
    -------
    dict
        Storms a year by law.
    """
    factors = fit.get("rate_factors", {})
    return {law: float(rate) * factors.get(law, 1.0) for law in fit["laws"]}


def anchor_series(study: SstStudy) -> np.ndarray:
    """Return the annual maxima that calibrate the rate: the study's own file, or the basin's rows of ``por_ams.csv``.

    Parameters
    ----------
    study : SstStudy
        The study; ``anchor_ams`` names its own file when it has one.

    Returns
    -------
    numpy.ndarray
        The annual maxima, in.
    """
    if study.anchor_ams is not None:
        return np.array([float(r["ams_in"]) for r in read_commented_csv(study.anchor_ams)])
    return np.array([float(r["ams_in"]) for r in read_commented_csv(study.tables / "por_ams.csv") if r["scale"] == BASIN_SCALE])


def fit_weights_and_rates(study: SstStudy, arrays: list[np.ndarray], header, link=None) -> dict:
    """Fit the seasonal storm weight and the G6 rates of one variant from its basin depths.

    The weight is log-linear in day of year with the recipe's ``storm_sampling.harmonics``, tilted so the season of pairs deeper than
    ``storm_sampling.target_depth_in`` matches the record's storms deeper than it, and normalized over the mass of pairs deeper than that
    depth (``weights_over_mass_above``), so a counted or fixed rate keeps its rate above it under the seasonal law. Each law's rate is the median, over the
    study's anchor return periods T, of the rate lambda with 1 - exp(-lambda p) = 1 / T, p the share of pairs deeper than the
    record's Weibull depth at T; under another count law, of the mean count whose link puts that depth at 1 / T
    (``count_law_rates``).

    Parameters
    ----------
    study : SstStudy
        The study.
    arrays : list of numpy.ndarray
        Each storm's basin depth at every placement, in.
    header : BlobHeader
        The catalog header (``load_grid``).
    link : stochastics.study.sst_steps.links.AnnualLink, optional
        The count law's link. Default the Poisson link.

    Returns
    -------
    dict
        ``laws``: each law's storm masses; ``rates``: each law's rate, storms a year; ``weights``: each storm's seasonal weight;
        ``theta``: the harmonic coefficients of the tilt; ``rate_factors``: each law's factor on a counted or fixed rate
        (``law_rate_factors``).
    """
    from stochastics.transposition import enumeration

    k, target_depth = study.recipe.storm_sampling.harmonics, study.recipe.storm_sampling.target_depth_in
    anchors = np.array(study.anchors_t, dtype=float)
    ams = anchor_series(study)
    depths = weibull_anchor_depths(ams, anchors)
    observed = [r for r in read_commented_csv(study.climatology / "basin_storms.csv") if float(r["depth_in"]) > target_depth]
    target = harmonics(day_of_year([datetime.fromisoformat(r["first_step_end_utc"].rstrip("Z"))
                                    for r in observed]), k).mean(axis=0)
    counts = np.array([a.size for a in arrays])
    exposure = np.array([1.0 / s.exposure_years for s in header.storms])
    days = day_of_year([s.storm_date for s in header.storms])
    share = np.array([float(np.mean(a > target_depth)) for a in arrays])
    keep = exposure * share > 0
    theta = fit_tilt(harmonics(days[keep], k), (exposure * share)[keep], target)
    raw = np.exp(harmonics(days, k) @ theta)
    weights = weights_over_mass_above(exposure, raw, share)
    laws = storm_laws(exposure, weights)
    rates = {}
    for name, q in laws.items():
        z, w = enumeration.pooled_exceedance(arrays, enumeration.pair_weights(counts, q))
        if link is None or link.is_poisson:
            rates[name] = float(np.median(-np.log1p(-1.0 / anchors) / enumeration.step_exceedance(z, w, depths)))
        else:
            rates[name] = float(np.median(count_law_rates(link, arrays, q, anchors, enumeration.step_exceedance(z, w, depths))))
    return {"laws": laws, "rates": rates, "weights": weights, "theta": theta, "rate_factors": law_rate_factors(exposure, weights)}


def count_law_rates(link, arrays: list[np.ndarray], q: np.ndarray, anchors: np.ndarray, survival: np.ndarray) -> np.ndarray:
    """Return each anchor's G6 rate on the basin's exact survival under a count law other than Poisson.

    An iid-mark law's rate is ``link.anchor_rate``; the water-year-coupled law's is ``anchor_mean`` of the model at the catalog's
    class masses at the basin (``links.basin_class_masses``), whose link cuts the basin curve at those masses exactly.

    Parameters
    ----------
    link : stochastics.study.sst_steps.links.AnnualLink
        The count law's link.
    arrays : list of numpy.ndarray
        Each storm's basin depth at every placement, in.
    q : numpy.ndarray
        Each storm's mass under the storm law.
    anchors : numpy.ndarray
        The anchor return periods, years.
    survival : numpy.ndarray
        The exact survival S(Q_T) of each anchor depth.

    Returns
    -------
    numpy.ndarray
        The rate of each anchor, storms a year; inf where the law cannot reach it.
    """
    from stochastics.study.sst_steps.links import basin_class_masses

    if not link.coupled:
        return np.array([link.anchor_rate(float(t), float(s)) for t, s in zip(anchors, survival, strict=True)])
    model = link.basin_anchor_model(basin_class_masses(arrays, q, link.boundaries))
    return np.array([model.anchor_mean(float(t), float(s)) for t, s in zip(anchors, survival, strict=True)])


def counted_rates(study: SstStudy, arrays: list[np.ndarray], laws: dict[str, np.ndarray]) -> dict[str, float]:
    """Return each law's counted rate: the record's basin storms deeper than ``COUNTED_ABOVE_IN`` over its years and the exact share
    of pairs deeper than that, the storm-count likelihood of ``lambda_scales.csv``'s ``mle`` without the bins.

    Parameters
    ----------
    study : SstStudy
        The study; ``por_storm_counts.csv`` holds the record's basin storms per water year.
    arrays : list of numpy.ndarray
        Each storm's basin depth at every placement.
    laws : dict
        Each law's storm masses.

    Returns
    -------
    dict
        Storms a year by law.

    Raises
    ------
    ValueError
        If the record holds no basin storm deeper than the depth, or the catalog no pair.
    """
    from stochastics.transposition import enumeration

    rows = [r for r in read_commented_csv(study.tables / "por_storm_counts.csv") if r["scale"] == BASIN_SCALE and float(r["depth_above_in"]) == COUNTED_ABOVE_IN]
    storms, years = sum(int(r["storms"]) for r in rows), len(rows)
    if storms == 0:
        raise ValueError(f"The record holds no basin storm deeper than {COUNTED_ABOVE_IN:g} in, so no rate can be counted; choose arrivals.rate calibrated.")
    counts = np.array([a.size for a in arrays])
    out = {}
    for name, q in laws.items():
        z, w = enumeration.pooled_exceedance(arrays, enumeration.pair_weights(counts, q))
        share = float(enumeration.step_exceedance(z, w, np.array([COUNTED_ABOVE_IN]))[0])
        if share <= 0.0:
            raise ValueError(f"No pair of the catalog is deeper than {COUNTED_ABOVE_IN:g} in at the basin, so no rate can be counted.")
        out[name] = storms / (years * share)
    return out


def draw_years(rng: np.random.Generator, q: np.ndarray, rate: float, placements: int, years: int = SYNTHETIC_YEARS, link=None) -> tuple[np.ndarray, ...]:
    """Return the storms, placements and years of ``years`` synthetic years of (storm, placement) draws.

    Poisson years (the default) draw their counts with ``rng.poisson``. An iid-mark count law draws them by its inverse CDF at one
    uniform a year (``links.AnnualLink.year_counts``). The water-year-coupled law draws each year's record water year and class
    activities, a dominating Poisson count of rate lambda max(1, max eps), and one acceptance uniform per draw: a draw is kept when its
    uniform times the year's ceiling is below the activity of its basin depth class, which is known only when its depth is
    (``Measure.add``), as ``stochastics.transposition.arrivals.coupled_year_maxima`` thins.

    Parameters
    ----------
    rng : numpy.random.Generator
        The generator; the counts are drawn first (after the coupled years' water years and activities), then the storms, then the
        placements, then the coupled law's acceptance uniforms.
    q : numpy.ndarray
        Each storm's mass.
    rate : float
        The arrival rate, storms a year.
    placements : int
        The placements, drawn uniformly.
    years : int, optional
        The years; ``SYNTHETIC_YEARS`` by default.
    link : stochastics.study.sst_steps.links.AnnualLink, optional
        The count law's link. Default the Poisson link.

    Returns
    -------
    tuple of numpy.ndarray
        Each draw's storm, placement and year; under the coupled law also each draw's acceptance uniform times its year's ceiling,
        and the years' class activities ``(years, classes)``.
    """
    if link is None or link.is_poisson:
        counts = rng.poisson(rate, years)
    elif not link.coupled:
        counts = link.year_counts(rng, rate, years)
    else:
        eps, ceiling = link.coupled_years(rng, years)
        counts = rng.poisson(rate * ceiling)
        labels = np.repeat(np.arange(years), counts)
        storms, chosen = rng.choice(q.size, labels.size, p=q), rng.integers(0, placements, labels.size)
        return storms, chosen, labels, rng.random(labels.size) * ceiling[labels], eps
    labels = np.repeat(np.arange(years), counts)
    return rng.choice(q.size, labels.size, p=q), rng.integers(0, placements, labels.size), labels


def sensitivity_variant(study: SstStudy, variant: str) -> bool:
    """Return whether a measure is the sensitivity variant at RainyDay's fixed rate, which stays a Poisson law under every count law.

    Parameters
    ----------
    study : SstStudy
        The study; a recipe whose own fixed rate is ``SENSITIVITY_RATE`` makes that measure the run's, not a sensitivity.
    variant : str
        The measure's name.

    Returns
    -------
    bool
        True for ``<grid>-qc-l10`` when the recipe's rate is not 10 storms a year.
    """
    rate = variant_parts(variant)[2]
    return isinstance(rate, float) and rate == SENSITIVITY_RATE and study.recipe.arrival_rate != SENSITIVITY_RATE


def depth_spectra(subs: list, normal: np.ndarray | None, shape: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int], np.ndarray]:
    """Return the sub-basin weight sums, the padded size and the spectra of the kernels ``w A / sum w``.

    Parameters
    ----------
    subs : list of tuple
        Each mask's cells and weights (``geometry``).
    normal : numpy.ndarray or None
        The normal grid A; None for the catalog as found.
    shape : tuple of int
        The grid's ``(rows, columns)``.

    Returns
    -------
    tuple
        Each mask's weight sum, the padded size and the conjugated kernel spectra (``correlation_spectrum``).
    """
    weights_sum = np.array([w.sum() for _, w in subs])
    kernels = np.zeros((len(subs), *shape))
    for k, (cells, w) in enumerate(subs):
        kernels[k].flat[cells] = w / weights_sum[k]
    if normal is not None:
        kernels *= normal
    pad, spectra = correlation_spectrum(kernels, shape)
    return weights_sum, pad, spectra


def critical_steps(storms, hours: float) -> int | None:
    """Return the critical duration in steps, or None when no storm is longer than it.

    Parameters
    ----------
    storms : sequence of BlobStorm
        The catalog's header entries.
    hours : float
        The critical duration, hours (``SstRecipe.critical_duration_hours``).

    Returns
    -------
    int or None
        The steps of a window; None when every storm is measured by its whole block.

    Raises
    ------
    ValueError
        If a catalog of longer storms has more than one step length, or the duration is not a whole number of its steps.
    """
    if all(s.steps * s.step_hours <= hours for s in storms):
        return None
    lengths = sorted({float(s.step_hours) for s in storms})
    if len(lengths) != 1:
        raise ValueError(f"A catalog measured over a critical duration needs one step length; it holds {lengths} hours.")
    steps = hours / lengths[0]
    if steps < 1 or steps != round(steps):
        raise ValueError(f"The critical duration of {hours:g} hours is not a whole number of the catalog's {lengths[0]:g}-hour steps.")
    return round(steps)


def window_totals(block: np.ndarray, steps: int, out: np.ndarray | None = None) -> np.ndarray:
    """Return the total field of every ``steps``-step window of a block, ``(windows, rows, columns)``, by a running sum.

    Window 0 sums the first ``steps`` steps; window s adds step s + steps - 1, less step s - 1, to window s - 1, as
    ``RainfallDurationMetrics.FindPeak`` slides its sum, so a cell dry in every step two windows do not share holds the same total
    in both, to the bit. A block of ``steps`` steps or fewer has one window, its whole total.

    Parameters
    ----------
    block : numpy.ndarray
        The ``(steps, rows, columns)`` block.
    steps : int
        The window's steps.
    out : numpy.ndarray, optional
        The float64 array to fill, ``(windows, rows, columns)``.

    Returns
    -------
    numpy.ndarray
        The window totals.
    """
    windows = max(1, block.shape[0] - steps + 1)
    if out is None:
        out = np.empty((windows, *block.shape[1:]))
    out[0] = block[:steps].sum(axis=0, dtype=np.float64)
    for s in range(1, windows):
        np.add(out[s - 1], block[s + steps - 1].astype(np.float64) - block[s - 1], out=out[s])
    return out


def choose_windows(depths: np.ndarray) -> np.ndarray:
    """Return each placement's window start: its deepest window, the earliest of tied windows.

    ``RainfallDurationMetrics.FindPeak`` keeps a window until a later one is strictly deeper, so of equal windows the earliest
    wins. The depths here carry FFT rounding, so a window less than ``TIE_RELATIVE`` times the storm's deepest window depth
    shallower than a placement's deepest ties with it.

    Parameters
    ----------
    depths : numpy.ndarray
        The ``(windows, placements)`` basin depths of one storm.

    Returns
    -------
    numpy.ndarray
        The window start of every placement, in steps.
    """
    deepest = depths.max(axis=0)
    tolerance = TIE_RELATIVE * float(deepest.max(initial=0.0))
    return np.argmax(depths >= deepest - tolerance, axis=0)


def qaqc_patches(study: SstStudy) -> dict[int, tuple[np.ndarray, ...]]:
    """Return the QA/QC patch by storm, ``(step, row, column, value written)``: the corrections the corrected totals hold.

    Parameters
    ----------
    study : SstStudy
        The study, whose work folder holds ``QAQC_PATCH``.

    Returns
    -------
    dict
        Each patched storm's steps, rows, columns and written values, in.
    """
    with np.load(study.work / QAQC_PATCH) as patch:
        storm, step, row, column, value = (patch[key] for key in ("storm", "step", "row", "column", "written_in"))
    out = {}
    for j in np.unique(storm).tolist():
        keep = storm == j
        out[int(j)] = (step[keep].astype(np.int64), row[keep].astype(np.int64), column[keep].astype(np.int64), value[keep])
    return out


def windows_path(study: SstStudy, stem: str) -> Path:
    """Return the file of a measure's window starts; ``stem`` is the variant with its ``-qc`` and without a fixed rate.

    Parameters
    ----------
    study : SstStudy
        The study.
    stem : str
        The measure's stem.

    Returns
    -------
    pathlib.Path
        ``<stem>-windows.npy`` in the work folder.
    """
    return study.work / f"{stem}-windows.npy"


def load_windows(study: SstStudy, stem: str, storms: int, placements: int) -> np.ndarray:
    """Return a measure's window starts, ``(storms, placements)``, as its ``measure`` phase wrote them.

    Parameters
    ----------
    study : SstStudy
        The study.
    stem : str
        The measure's stem (``windows_path``).
    storms : int
        The catalog's storms.
    placements : int
        The placements.

    Returns
    -------
    numpy.ndarray
        Each pair's window start, in steps.

    Raises
    ------
    FileNotFoundError
        If the measure has not written its window starts.
    ValueError
        If the file holds another shape than ``(storms, placements)``.
    """
    path = windows_path(study, stem)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing: run the {stem} measure first.")
    starts = np.load(path)
    if starts.shape != (storms, placements):
        raise ValueError(f"{path.name} holds {starts.shape} window starts; the catalog has {storms} storms x {placements} placements.")
    return starts


class WholeBlocks:
    """The pairs of a catalog whose storms fit the critical duration, each storm measured by its stored total field.

    Parameters
    ----------
    study : SstStudy
        The study.
    grid : Grid
        The catalog grid.
    subs : list of tuple
        Each mask's cells and weights, the basin's last (``geometry``).
    normal : numpy.ndarray or None
        The variant's normal grid; None for the catalog as found.
    qc : bool
        Whether to read the corrected totals.
    row_shift, column_shift : numpy.ndarray
        The placement shifts.
    """

    def __init__(self, study: SstStudy, grid, subs: list, normal: np.ndarray | None, qc: bool, row_shift: np.ndarray,
                 column_shift: np.ndarray) -> None:
        self.totals = np.load(study.totals_qc if qc else study.totals, mmap_mode="r")
        self.normal, self.row_shift, self.column_shift, self.columns = normal, row_shift, column_shift, grid.columns
        self.weights_sum, self.pad, self.spectra = depth_spectra(subs, normal, (grid.rows, grid.columns))
        self.cells = np.unique(np.concatenate([c for c, _ in subs]))
        rows, columns = np.divmod(self.cells, grid.columns)
        if (rows.min() + row_shift.min() < 0 or columns.min() + column_shift.min() < 0 or rows.max() + row_shift.max() >= grid.rows
                or columns.max() + column_shift.max() >= grid.columns):
            raise ValueError("A sub-basin cell leaves the grid at some placement: the sub-basins must lie in the region watershed.")
        self.gain = np.ones(self.cells.size) if normal is None else normal.flat[self.cells]
        self._reach = None

    def divide(self, total: np.ndarray) -> np.ndarray:
        """Return F = T / A of a storm's total field (T itself for the catalog as found).

        Parameters
        ----------
        total : numpy.ndarray
            The storm's ``(rows, columns)`` total field T, in.

        Returns
        -------
        numpy.ndarray
            F, the field the kernels ``w A`` correlate.
        """
        return total if self.normal is None else total / self.normal

    def field(self, j: int) -> np.ndarray:
        """Return storm ``j``'s F = T / A.

        Parameters
        ----------
        j : int
            The storm's catalog index.

        Returns
        -------
        numpy.ndarray
            The storm's ``(rows, columns)`` F.
        """
        return self.divide(np.asarray(self.totals[j]))

    def basin_depth(self, field: np.ndarray) -> np.ndarray:
        """Return the basin depth of a field at every placement, on the basin's own mask.

        Parameters
        ----------
        field : numpy.ndarray
            The storm's F (``field``).

        Returns
        -------
        numpy.ndarray
            The basin depth at each placement, in.
        """
        return correlate(field, self.spectra[-1:], self.pad, self.row_shift, self.column_shift)[0]

    def basin(self):
        """Yield ``(storm, basin depth at every placement)``, on the basin's own mask.

        Yields
        ------
        tuple
            The storm's catalog index and its basin depth at each placement, in.
        """
        for j in range(self.totals.shape[0]):
            yield j, self.basin_depth(self.field(j))

    def scale_depth(self, field: np.ndarray, matrix: np.ndarray, cells: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        """Return a field's ``(scales, placements)`` depths and each watershed cell's largest depth (None without ``cells``).

        A cell's largest depth is the largest F any placement puts on it, times the cell's normal value.

        Parameters
        ----------
        field : numpy.ndarray
            The storm's F (``field``).
        matrix : numpy.ndarray
            The weight matrix from mask depths to scale depths (``scale_matrix``).
        cells : bool, optional
            Whether to find each watershed cell's largest depth.

        Returns
        -------
        tuple
            The ``(scales, placements)`` depths, in, and each watershed cell's largest depth, in, or None.
        """
        pad = self.pad
        depth = matrix @ correlate(field, self.spectra, pad, self.row_shift, self.column_shift)
        if not cells:
            return depth, None
        if self._reach is None:
            reach = np.zeros(pad, dtype=bool)
            reach[self.row_shift % pad[0], self.column_shift % pad[1]] = True
            self._reach = reach
        reach = self._reach
        cell_rows, cell_columns = np.divmod(self.cells, self.columns)
        largest = np.zeros(self.cells.size)
        descending = np.argsort(field, axis=None)[::-1]
        open_cells = np.arange(self.cells.size)
        for begin in range(0, descending.size, 512):
            batch = descending[begin:begin + 512]
            batch_rows, batch_columns = np.divmod(batch, self.columns)
            hit = reach[(batch_rows[:, None] - cell_rows[open_cells]) % pad[0],
                        (batch_columns[:, None] - cell_columns[open_cells]) % pad[1]]
            found = hit.any(axis=0)
            where = hit.argmax(axis=0)[found]
            taken = open_cells[found]
            largest[taken] = field.flat[batch[where]] * self.gain[taken]
            open_cells = open_cells[~found]
            if open_cells.size == 0:
                break
        return depth, largest

    def scales(self, matrix: np.ndarray, cells: bool = True):
        """Yield ``(storm, (scales, placements) depths, each watershed cell's largest depth or None)``.

        Parameters
        ----------
        matrix : numpy.ndarray
            The weight matrix from mask depths to scale depths (``scale_matrix``).
        cells : bool, optional
            Whether to find each watershed cell's largest depth.

        Yields
        ------
        tuple
            Each storm's catalog index, its scale depths and its cells' largest depths (``scale_depth``).
        """
        for j in range(self.totals.shape[0]):
            depth, largest = self.scale_depth(self.field(j), matrix, cells)
            yield j, depth, largest

    def cell_chunks(self, field: np.ndarray):
        """Yield ``(cells, depth)``: the depth on a run of watershed cells at every placement, ``(chunk, placements)``.

        Parameters
        ----------
        field : numpy.ndarray
            The storm's F (``field``).

        Yields
        ------
        tuple
            The slice of watershed cells and their depths at each placement, in; about ``CELL_CHUNK_VALUES`` values a run.
        """
        flat = np.ascontiguousarray(field).reshape(-1)
        placement = self.row_shift * self.columns + self.column_shift
        chunk = max(1, CELL_CHUNK_VALUES // self.row_shift.size)
        for begin in range(0, self.cells.size, chunk):
            chosen = slice(begin, min(begin + chunk, self.cells.size))
            depth = flat.take(self.cells[chosen, None] + placement[None, :])
            depth *= self.gain[chosen, None]
            yield chosen, depth

    def cell_depths(self):
        """Yield ``(storm, (cells, placements) depth on every watershed cell)``.

        Yields
        ------
        tuple
            Each storm's catalog index and the depth, in, on every watershed cell at every placement.
        """
        for j in range(self.totals.shape[0]):
            out = np.empty((self.cells.size, self.row_shift.size))
            for chosen, depth in self.cell_chunks(self.field(j)):
                out[chosen] = depth
            yield j, out


class CriticalWindows:
    """The pairs of a catalog of storms longer than the critical duration, each measured on its own deepest window.

    The pair (j, d) reads the window s*(j, d) of ``steps`` steps whose basin depth is deepest at placement d, the earliest of
    tied windows (``choose_windows``), as ``TranspositionDepthTable.create`` measures it at a critical duration. The basin
    depths of every window come from one batched FFT correlation over the box the placements reach; the chosen windows' depths
    at every sub-basin and cell from the watershed cells gathered at each placement's shift. The box, its padded size and the
    window totals depend on the masks and placements only, so every normal grid of a study shares them (``window_fields``).

    Parameters
    ----------
    study : SstStudy
        The study.
    grid : Grid
        The catalog grid.
    subs : list of tuple
        Each mask's cells and weights, the basin's last (``geometry``).
    normal : numpy.ndarray or None
        The variant's normal grid; None for the catalog as found.
    qc : bool
        Whether the blocks take the QA/QC patch, as the corrected totals do.
    row_shift, column_shift : numpy.ndarray
        The placement shifts.
    steps : int
        The critical duration in steps.
    """

    def __init__(self, study: SstStudy, grid, subs: list, normal: np.ndarray | None, qc: bool, row_shift: np.ndarray,
                 column_shift: np.ndarray, steps: int) -> None:
        from scipy import fft

        self.study, self.qc, self.steps, self.placements = study, qc, steps, row_shift.size
        self.cells = np.unique(np.concatenate([c for c, _ in subs]))
        self.gain = np.ones(self.cells.size) if normal is None else normal.flat[self.cells]
        weights_sum = np.array([w.sum() for _, w in subs])
        weights = np.zeros((self.cells.size, len(subs)))
        for k, (cells, w) in enumerate(subs):
            weights[np.searchsorted(self.cells, cells), k] = w / weights_sum[k]
        self.weights = weights * self.gain[:, None]
        rows, columns = np.divmod(self.cells, grid.columns)
        top, left = int(rows.min() + row_shift.min()), int(columns.min() + column_shift.min())
        height = int(rows.max() + row_shift.max()) + 1 - top
        width = int(columns.max() + column_shift.max()) + 1 - left
        if top < 0 or left < 0 or top + height > grid.rows or left + width > grid.columns:
            raise ValueError("A sub-basin cell leaves the grid at some placement: the sub-basins must lie in the region watershed.")
        self.box = (slice(top, top + height), slice(left, left + width))
        self.pad = (fft.next_fast_len(height, real=True), fft.next_fast_len(width, real=True))
        self.normal = None if normal is None else normal[self.box]
        kernel = np.zeros(self.pad)
        kernel[rows - rows.min(), columns - columns.min()] = self.weights[:, -1]
        self.spectrum = np.conj(fft.rfft2(kernel))
        self.shift = (row_shift - row_shift.min(), column_shift - column_shift.min())
        self.cell_offset = (rows - rows.min()) * self.pad[1] + (columns - columns.min())
        self.placement_offset = self.shift[0] * self.pad[1] + self.shift[1]
        self.starts: np.ndarray | None = None
        self._rows = None

    def window_fields(self, block: np.ndarray, patch: tuple | None = None) -> np.ndarray:
        """Return T of every window of a block over the box the placements reach, ``(windows, *pad)``, zero-padded, before T / A.

        ``patch`` is the storm's QA/QC patch, ``(step, row, column, value written)``; a cell outside the box changes no pair.

        Parameters
        ----------
        block : numpy.ndarray
            The storm's ``(steps, rows, columns)`` block, in.
        patch : tuple, optional
            The storm's QA/QC patch (``qaqc_patches``); None reads the block as it is.

        Returns
        -------
        numpy.ndarray
            T of every window, in, zero outside the box.
        """
        part = block[:, self.box[0], self.box[1]]
        if patch is not None:
            part = part.copy()
            step, row, column, value = patch
            row, column = row - self.box[0].start, column - self.box[1].start
            keep = (row >= 0) & (row < part.shape[1]) & (column >= 0) & (column < part.shape[2])
            part[step[keep], row[keep], column[keep]] = value[keep]
        out = np.zeros((max(1, part.shape[0] - self.steps + 1), *self.pad))
        window_totals(part, self.steps, out[:, :part.shape[1], :part.shape[2]])
        return out

    def divide(self, totals: np.ndarray, copy: bool = True) -> np.ndarray:
        """Return F = T / A of ``window_fields``' totals, a copy unless ``copy`` is False (T itself for the catalog as found).

        Parameters
        ----------
        totals : numpy.ndarray
            T of every window (``window_fields``).
        copy : bool, optional
            Whether to divide a copy; False divides ``totals`` in place.

        Returns
        -------
        numpy.ndarray
            F of every window, ``(windows, *pad)``.
        """
        if self.normal is None:
            return totals
        out = totals.copy() if copy else totals
        out[:, :self.normal.shape[0], :self.normal.shape[1]] /= self.normal
        return out

    def fields(self, block: np.ndarray, patch: tuple | None = None) -> np.ndarray:
        """Return F = T / A of every window of a block over the box the placements reach, ``(windows, *pad)``, zero-padded.

        ``patch`` is the storm's QA/QC patch, ``(step, row, column, value written)``; a cell outside the box changes no pair.

        Parameters
        ----------
        block : numpy.ndarray
            The storm's ``(steps, rows, columns)`` block, in.
        patch : tuple, optional
            The storm's QA/QC patch (``qaqc_patches``); None reads the block as it is.

        Returns
        -------
        numpy.ndarray
            F of every window.
        """
        return self.divide(self.window_fields(block, patch), copy=False)

    def blocks(self):
        """Yield ``(storm, F of every window)`` of every catalog storm, with the QA/QC patch when the variant is corrected.

        Yields
        ------
        tuple
            Each storm's catalog index and F of its every window (``fields``).
        """
        patches = qaqc_patches(self.study) if self.qc else {}
        for j, _storm, block in catalog_blocks(self.study.catalog):
            yield j, self.fields(block, patches.get(j))

    def basin_depths(self, fields: np.ndarray) -> np.ndarray:
        """Return the basin depth of every window at every placement, ``(windows, placements)``, rounding noise clipped at 0.

        Parameters
        ----------
        fields : numpy.ndarray
            F of every window (``fields``).

        Returns
        -------
        numpy.ndarray
            The basin depths, in.
        """
        from scipy import fft

        if self._rows is None:
            self._rows = np.unique(self.shift[0], return_inverse=True)
        rows, at = self._rows
        product = fft.rfft2(fields, axes=(-2, -1), workers=-1) * self.spectrum
        surfaces = inverse_rows(product, self.pad, rows)
        return np.maximum(surfaces[:, at, self.shift[1]], 0.0)

    def cell_values(self, fields: np.ndarray, starts: np.ndarray):
        """Yield ``(cells, F)``: F at a run of watershed cells' shifts in each placement's window, ``(chunk, placements)``.

        Parameters
        ----------
        fields : numpy.ndarray
            F of every window (``fields``).
        starts : numpy.ndarray
            Each placement's window start, in steps.

        Yields
        ------
        tuple
            The slice of watershed cells and their F at each placement; about ``CELL_CHUNK_VALUES`` values a run.
        """
        flat = fields.reshape(-1)
        base = starts.astype(np.int64) * (self.pad[0] * self.pad[1]) + self.placement_offset
        chunk = max(1, CELL_CHUNK_VALUES // self.placements)
        for begin in range(0, self.cells.size, chunk):
            chosen = slice(begin, min(begin + chunk, self.cells.size))
            yield chosen, flat[self.cell_offset[chosen, None] + base[None, :]]

    def subbasin_depths(self, fields: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the ``(sub-basins, placements)`` depths of the windows ``starts`` and each watershed cell's largest F.

        Parameters
        ----------
        fields : numpy.ndarray
            F of every window (``fields``).
        starts : numpy.ndarray
            Each placement's window start, in steps.

        Returns
        -------
        tuple of numpy.ndarray
            Each mask's depth at each placement, in, the basin's last, and each watershed cell's largest F over the placements.
        """
        depths = np.zeros((self.weights.shape[1], self.placements))
        largest = np.empty(self.cells.size)
        for chosen, values in self.cell_values(fields, starts):
            depths += self.weights[chosen].T @ values
            largest[chosen] = values.max(axis=1)
        return depths, largest

    def basin(self):
        """Yield ``(storm, basin depth of the chosen window at every placement)``; ``starts`` holds the choice after the pass.

        Yields
        ------
        tuple
            Each storm's catalog index and the basin depth, in, of each placement's chosen window (``choose_windows``).
        """
        starts = []
        for j, fields in self.blocks():
            depths = self.basin_depths(fields)
            start = choose_windows(depths)
            starts.append(start.astype(np.int16))
            yield j, depths[start, np.arange(self.placements)]
        self.starts = np.stack(starts)

    def window_starts(self) -> np.ndarray:
        """Return the window starts, ``(storms, placements)``, choosing them by a basin pass when no pass has.

        Returns
        -------
        numpy.ndarray
            Each pair's window start, in steps.
        """
        if self.starts is None:
            for _ in self.basin():
                pass
        return self.starts

    def scales(self, matrix: np.ndarray, cells: bool = True):
        """Yield ``(storm, (scales, placements) depths, each watershed cell's largest depth or None)`` of the chosen windows.

        Parameters
        ----------
        matrix : numpy.ndarray
            The weight matrix from mask depths to scale depths (``scale_matrix``).
        cells : bool, optional
            Whether to give each watershed cell's largest depth.

        Yields
        ------
        tuple
            Each storm's catalog index, its scale depths, in, and its cells' largest depths, in, or None.
        """
        starts = self.window_starts()
        for j, fields in self.blocks():
            depths, largest = self.subbasin_depths(fields, starts[j])
            yield j, matrix @ depths, (largest * self.gain if cells else None)

    def cell_chunks(self, fields: np.ndarray, starts: np.ndarray):
        """Yield ``(cells, depth)``: the depth on a run of watershed cells in each placement's window, ``(chunk, placements)``.

        Parameters
        ----------
        fields : numpy.ndarray
            F of every window (``fields``).
        starts : numpy.ndarray
            Each placement's window start, in steps.

        Yields
        ------
        tuple
            The slice of watershed cells and their depths at each placement, in.
        """
        for chosen, values in self.cell_values(fields, starts):
            yield chosen, values * self.gain[chosen, None]

    def cell_depths(self):
        """Yield ``(storm, (cells, placements) depth on every watershed cell)`` of the chosen windows.

        Yields
        ------
        tuple
            Each storm's catalog index and the depth, in, on every watershed cell at every placement.
        """
        starts = self.window_starts()
        for j, fields in self.blocks():
            out = np.empty((self.cells.size, self.placements))
            for chosen, values in self.cell_values(fields, starts[j]):
                np.multiply(values, self.gain[chosen, None], out=out[chosen])
            yield j, out


def pair_measure(study: SstStudy, header, grid, subs: list, normal: np.ndarray | None, qc: bool, row_shift: np.ndarray,
                 column_shift: np.ndarray) -> WholeBlocks | CriticalWindows:
    """Return the measure of a variant's pairs: whole blocks, or critical windows when a storm is longer than the critical duration.

    Parameters
    ----------
    study : SstStudy
        The study.
    header : BlobHeader
        The catalog header (``load_grid``).
    grid : Grid
        The catalog grid.
    subs : list of tuple
        Each mask's cells and weights, the basin's last (``geometry``).
    normal : numpy.ndarray or None
        The variant's normal grid; None for the catalog as found.
    qc : bool
        Whether the variant reads the QA/QC corrections.
    row_shift, column_shift : numpy.ndarray
        The placement shifts, in cells.

    Returns
    -------
    WholeBlocks or CriticalWindows
        The pairs' measure.
    """
    steps = critical_steps(header.storms, study.recipe.critical_duration_hours)
    if steps is None:
        return WholeBlocks(study, grid, subs, normal, qc, row_shift, column_shift)
    return CriticalWindows(study, grid, subs, normal, qc, row_shift, column_shift, steps)


def scale_depths(study: SstStudy, variant: str, qc: bool = False):
    """Yield ``(storm, depth)``, ``depth`` the ``(scales, placements)`` depths of ``phase_measure``'s scale pass.

    A catalog of storm groups reads the measure's stored window starts when it has them, and chooses them by a basin pass when not.

    Parameters
    ----------
    study : SstStudy
        The study.
    variant : str
        The normal grid, ``source`` for the catalog as found.
    qc : bool, optional
        Whether to read the QA/QC corrections.

    Yields
    ------
    tuple
        Each storm's catalog index and its depth, in, at every scale and placement.
    """
    header, grid = load_grid(study)
    shape = (grid.rows, grid.columns)
    names, subs, row_shift, column_shift = geometry(study, grid)
    _, members = scale_table(study)
    matrix, _ = scale_matrix(names, subs, members)
    pairs = pair_measure(study, header, grid, subs, load_normal(study, variant, shape), qc, row_shift, column_shift)
    stem = f"{variant}-qc" if qc else variant
    if isinstance(pairs, CriticalWindows) and windows_path(study, stem).exists():
        pairs.starts = load_windows(study, stem, len(header.storms), row_shift.size)
    for j, depth, _ in pairs.scales(matrix, cells=False):
        yield j, depth


def add_sparse(total: np.ndarray, scale: float, counts: np.ndarray) -> None:
    """Add ``scale * counts`` to ``total`` where a count is not zero, which is ``total += scale * counts`` to the bit.

    A zero count adds an exact +0.0, which leaves a sum of non-negative masses as it was, so only the counts hit are added.
    """
    if not total.flags.c_contiguous:
        raise ValueError("The sum must be contiguous, so that its flat view writes through.")
    flat, counted = total.reshape(-1), counts.reshape(-1)
    hit = np.flatnonzero(counted)
    flat[hit] += scale * counted[hit]


def scatter_max(target: np.ndarray, rows: np.ndarray, values: np.ndarray) -> None:
    """Raise ``target[rows[i]]`` to ``values[i]`` where it is larger, as ``np.maximum.at`` does, by one sort.

    The maximum is exact and the values hold no NaN, so the order of the comparisons changes no bit: a tie keeps the target's value.

    Parameters
    ----------
    target : numpy.ndarray
        The array raised in place, indexed on its first axis.
    rows : numpy.ndarray
        The row of ``target`` each value raises; a row may repeat.
    values : numpy.ndarray
        The values, one per row index, each shaped like a row of ``target``.
    """
    order = np.argsort(rows, kind="stable")
    rows, values = rows[order], values[order]
    first = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
    at = rows[first]
    target[at] = np.maximum(target[at], np.maximum.reduceat(values, first, axis=0))


class StormSums:
    """What every law and rate of a measure reads from one storm's ``(scales, placements)`` depths, computed once.

    Parameters
    ----------
    depth : numpy.ndarray
        The storm's depths.
    basin : int
        The basin's row.
    boundaries : tuple of float, optional
        The water-year-coupled law's class boundaries on the basin depth; with them ``class_tally`` holds the tally split by each
        placement's class, ``(classes, scales, bins)``. Default none, no split.
    """

    def __init__(self, depth: np.ndarray, basin: int, boundaries: tuple[float, ...] = ()) -> None:
        scales = depth.shape[0]
        bins = depth_bins(depth)
        offset = np.arange(scales)[:, None] * (BINS + 1)
        self.depth = depth
        self.basin = basin
        self.tally = np.bincount((bins + offset).ravel(), minlength=scales * (BINS + 1)).reshape(scales, BINS + 1)
        at_basin = depth[basin]
        self.classes = None
        if boundaries:
            from stochastics.study.sst_steps.links import pair_classes

            self.classes = pair_classes(at_basin, boundaries)
            width = len(boundaries) + 1
            split = bins + offset + self.classes[None, :] * (scales * (BINS + 1))
            self.class_tally = np.bincount(split.ravel(), minlength=width * scales * (BINS + 1)).reshape(width, scales, BINS + 1)
        self.storm_max = depth.max(axis=1)
        order = np.argsort(at_basin, kind="stable")
        self.best, self.median = order[-1], order[order.size // 2]
        self.above = [(depth > t).sum(axis=1) for t in MONTH_DEPTHS_IN]
        self.given = []
        for t in BASIN_GIVEN_IN:
            kept = depth[:, at_basin > t]
            if kept.shape[1] == 0:
                self.given.append(None)
                continue
            self.given.append((kept @ kept.T, kept.sum(axis=1), (kept / kept[basin]).sum(axis=1), kept.shape[1]))


class Measure:
    """One measure of a catalog, a normal grid read with or without the QA/QC patch, and the variants that fix its rate.

    The basin pass's depths fit the seasonal weight and the rates; the scale pass's sums are shared by the variants, which differ only in
    their arrival rate and so in their synthetic years.

    Parameters
    ----------
    grid : str
        The normal grid, ``source`` for the catalog as found.
    qc : bool
        Whether the blocks or totals take the QA/QC patch.
    rates : list
        The fixed rate of each variant, ``COUNTED`` for the counted rate, None for the fitted rates.
    """

    def __init__(self, grid: str, qc: bool, rates: list) -> None:
        self.grid, self.qc, self.rates = grid, qc, list(rates)
        self.stem = f"{grid}-qc" if qc else grid
        self.arrays: list[np.ndarray] = []
        self.starts: list[np.ndarray] = []

    def outputs(self) -> list[str]:
        """Return the file stem of each variant."""
        return [self.stem + (f"-{COUNTED}" if rate == COUNTED else f"-l{rate:g}" if rate else "") for rate in self.rates]

    def fit(self, study: SstStudy, header, row_shift: np.ndarray, column_shift: np.ndarray, cell_km: float, labels: list[str],
            placements: int) -> None:
        """Fit the variant's weights and rates from the basin pass, and lay out the scale pass's sums.

        The recipe's count law (``links.study_link``) calibrates the rates and draws the synthetic years of every variant but the
        sensitivity variant, which stays Poisson; the water-year-coupled law also lays out the class split of the counts.
        """
        from stochastics.study.sst_steps.links import POISSON, study_link

        self.link = study_link(study)
        self.variant_links = [POISSON if sensitivity_variant(study, output) else self.link for output in self.outputs()]
        fit = fit_weights_and_rates(study, self.arrays, header, self.link)
        self.source_km, self.group = storm_groups(np.array([int(np.argmax(a)) for a in self.arrays]), row_shift, column_shift, cell_km)
        counted = counted_rates(study, self.arrays, fit["laws"]) if COUNTED in self.rates else None
        self.arrays = []
        self.fit_result = fit
        self.laws = list(fit["laws"])
        self.variant_rates = [dict(counted) if rate == COUNTED else fixed_rates(fit, rate) if rate else dict(fit["rates"])
                              for rate in self.rates]
        storms, scales, laws = len(header.storms), len(labels), len(self.laws)
        self.counts = np.zeros((laws, 2, scales, BINS + 1))
        self.month_mass = np.zeros((laws, 12, len(MONTH_DEPTHS_IN), scales))
        self.second = np.zeros((laws, len(BASIN_GIVEN_IN), scales, scales))
        self.first = np.zeros((laws, len(BASIN_GIVEN_IN), scales))
        self.ratio = np.zeros((laws, len(BASIN_GIVEN_IN), scales))
        self.given_mass = np.zeros((laws, len(BASIN_GIVEN_IN)))
        self.storm_max = np.zeros((storms, scales))
        self.best_placement = np.zeros(storms, dtype=np.int64)
        self.median_placement = np.zeros(storms, dtype=np.int64)
        self.cell_max = None
        self.class_counts = np.zeros((laws, self.link.classes, scales, BINS + 1)) if self.link.coupled else None
        self.years = []
        sampled = study.recipe.sampling.rainfall
        for rates, link in zip(self.variant_rates, self.variant_links, strict=True):
            rng = np.random.default_rng(sampled.seed)
            draws = {law: draw_years(rng, fit["laws"][law], rates[law], placements, sampled.years, link) for law in self.laws}
            by_storm = {law: np.argsort(draws[law][0], kind="stable") for law in self.laws}
            splits = {law: np.searchsorted(draws[law][0][by_storm[law]], np.arange(storms + 1)) for law in self.laws}
            year_max = {law: np.zeros((sampled.years, scales), dtype=np.float32) for law in self.laws}
            self.years.append((draws, by_storm, splits, year_max))

    def add(self, j: int, sums: StormSums, largest: np.ndarray, month: int, placements: int) -> None:
        """Add storm ``j``'s scale-pass sums under every law, and its draws to every variant's synthetic years."""
        laws = self.fit_result["laws"]
        self.storm_max[j] = sums.storm_max
        self.best_placement[j], self.median_placement[j] = sums.best, sums.median
        for a, law in enumerate(self.laws):
            mass = laws[law][j] / placements
            add_sparse(self.counts[a, self.group[j]], mass, sums.tally)
            if self.class_counts is not None:
                add_sparse(self.class_counts[a], mass, sums.class_tally)
            for k in range(len(MONTH_DEPTHS_IN)):
                self.month_mass[a, month - 1, k] += mass * sums.above[k]
        for k, given in enumerate(sums.given):
            if given is None:
                continue
            product, total, shares, kept = given
            for a, law in enumerate(self.laws):
                mass = laws[law][j] / placements
                self.second[a, k] += mass * product
                self.first[a, k] += mass * total
                self.ratio[a, k] += mass * shares
                self.given_mass[a, k] += mass * kept
        for draws, by_storm, splits, year_max in self.years:
            for law in self.laws:
                chosen = by_storm[law][splits[law][j]:splits[law][j + 1]]
                if chosen.size and len(draws[law]) == 5:  # the coupled law keeps a draw by its basin depth's class activity
                    _storms, where, year, threshold, eps = draws[law]
                    classes = sums.classes[where[chosen]]
                    chosen = chosen[threshold[chosen] < eps[year[chosen], classes]]
                if chosen.size:
                    scatter_max(year_max[law], draws[law][2][chosen], sums.depth[:, draws[law][1][chosen]].T.astype(np.float32))
        if self.cell_max is None:
            self.cell_max = np.zeros(largest.size)
        np.maximum(self.cell_max, largest, out=self.cell_max)

    def save(self, study: SstStudy, labels: list[str], months: np.ndarray, cell_order: np.ndarray, placements: int) -> None:
        """Write every variant's ``<variant>[-qc][-l<rate>|-counted].npz``."""
        fit = self.fit_result
        if self.cell_max is None:
            self.cell_max = np.zeros(cell_order.size)
        study.work.mkdir(parents=True, exist_ok=True)
        for output, rates, (_draws, _by_storm, _splits, year_max) in zip(self.outputs(), self.variant_rates, self.years, strict=True):
            temporary = study.work / f"{output}.tmp.npz"
            np.savez_compressed(temporary, labels=np.array(labels), laws=np.array(self.laws), group=self.group, source_km=self.source_km,
                                months=months,
                                counts=self.counts, month_mass=self.month_mass, second=self.second, first=self.first, ratio=self.ratio,
                                given_mass=self.given_mass, storm_max=self.storm_max, best_placement=self.best_placement,
                                median_placement=self.median_placement, cell_order=cell_order, cell_max=self.cell_max,
                                rates=np.array([rates[law] for law in self.laws]), weights=fit["weights"],
                                theta=fit["theta"], placements=placements,
                                **{f"year_max_{law}": year_max[law] for law in self.laws},
                                **({} if self.class_counts is None else {"class_counts": self.class_counts,
                                                                         "class_boundaries": np.array(self.link.boundaries)}))
            temporary.replace(study.work / f"{output}.npz")


BASIN_PASS_BYTES = 1 << 30
"""The basin depths held at once by a catalog of storm groups: its measures are read together, a batch of them per pass of the catalog,
and each holds its basin depths (storms x placements, float64) until its fit."""


def measures_of(variants: list[tuple[str, bool, float | str | None]]) -> list[Measure]:
    """Return the measures of ``(grid, qc, rate)`` variants, in their order, each with the rates of its variants."""
    found: dict[tuple[str, bool], list] = {}
    for grid, qc, rate in variants:
        found.setdefault((grid, qc), []).append(rate)
    return [Measure(grid, qc, rates) for (grid, qc), rates in found.items()]


def by_grid(measures: list[Measure]) -> dict[str, list[Measure]]:
    """Return the measures of each normal grid, in the order the grids first appear."""
    out: dict[str, list[Measure]] = {}
    for m in measures:
        out.setdefault(m.grid, []).append(m)
    return out


def same_bits(left: np.ndarray, right: np.ndarray) -> bool:
    """Return whether two float64 arrays hold the same bits, so a computation on one gives the other's result to the bit."""
    return left.shape == right.shape and np.array_equal(left.view(np.uint64), right.view(np.uint64))


def phase_measures(study: SstStudy, variants: list[tuple[str, bool, float | str | None]], progress=NO_PROGRESS) -> int:
    """Run the basin pass and the scale pass of every ``(grid, qc, rate)`` variant together and write each one's ``.npz``.

    Each variant's file holds what ``phase_measure`` alone would write. The variants share what they can: a catalog of storm groups is
    decoded once a pass for every grid, and its window totals are summed once; the corrected and uncorrected measures of one grid share every
    storm the QA/QC patch leaves alone; the variants of one measure, which differ only in their fixed rate, share both passes and every sum
    but their synthetic years. ``progress`` counts two passes of every variant, as ``run`` does.
    """
    header, grid = load_grid(study)
    shape = (grid.rows, grid.columns)
    names, subs, row_shift, column_shift = geometry(study, grid)
    _, members = scale_table(study)
    matrix, labels = scale_matrix(names, subs, members)
    basin = labels.index(BASIN_SCALE)
    storms, placements = len(header.storms), row_shift.size
    months = np.array([s.storm_date.month for s in header.storms])
    measures = measures_of(variants)
    steps = critical_steps(header.storms, study.recipe.critical_duration_hours)
    context = (study, header, grid, shape, subs, row_shift, column_shift, matrix, labels, basin, storms, placements, months)
    if steps is None:
        groups = list(by_grid(measures).values())
    else:
        groups, batch, held = [], [], 0
        each = storms * placements * 8
        for same_grid in by_grid(measures).values():
            if batch and held + each * len(same_grid) > BASIN_PASS_BYTES:
                groups.append(batch)
                batch, held = [], 0
            batch += same_grid
            held += each * len(same_grid)
        groups.append(batch)
    done = 0
    for batch in groups:
        width = sum(len(m.rates) for m in batch)
        counter = Offset(progress, done, 2 * storms * len(variants))
        if steps is None:
            measure_whole_blocks(context, batch, counter, width)
        else:
            measure_windows(context, batch, steps, counter, width)
        done += 2 * storms * width
    return 0


def _report_basin_pass(m: Measure, started: float, storms: int, placements: int, labels: list[str], steps: int | None) -> None:
    """Print a measure's basin-pass line, as the one-variant phase did."""
    print(f"[{m.grid}] basin pass {time.perf_counter() - started:.0f} s: lambda {m.variant_rates[0]}", flush=True)
    windows = f", {steps}-step windows" if steps is not None else ""
    print(f"[{m.grid}] {storms} storms x {placements} placements, {len(labels)} scales{windows}", flush=True)


def measure_whole_blocks(context: tuple, batch: list[Measure], progress, width: int) -> None:
    """Measure one grid's measures of a catalog of whole blocks: its stored totals, the corrected ones where a measure takes them."""
    study, header, grid, shape, subs, row_shift, column_shift, matrix, labels, basin, storms, placements, months = context
    started = time.perf_counter()
    pairs = WholeBlocks(study, grid, subs, load_normal(study, batch[0].grid, shape), False, row_shift, column_shift)
    totals = {qc: np.load(study.totals_qc if qc else study.totals, mmap_mode="r") for qc in dict.fromkeys(m.qc for m in batch)}

    def fields(j: int) -> dict[bool, np.ndarray]:
        rows = {qc: np.asarray(values[j]) for qc, values in totals.items()}
        if len(rows) == 2 and same_bits(rows[False], rows[True]):
            rows[True] = rows[False]
        out = {}
        for qc, row in rows.items():
            twin = next((q for q in out if rows[q] is row), None)
            out[qc] = out[twin] if twin is not None else pairs.divide(row)
        return out

    for j in range(storms):
        found = fields(j)
        depths: dict[int, np.ndarray] = {}
        for m in batch:
            key = id(found[m.qc])
            if key not in depths:
                depths[key] = pairs.basin_depth(found[m.qc])
            m.arrays.append(depths[key])
        progress.count((j + 1) * width, 2 * storms * width)
    for m in batch:
        m.fit(study, header, row_shift, column_shift, grid.cell_width / 1000.0, labels, placements)
        _report_basin_pass(m, started, storms, placements, labels, None)
    for j in range(storms):
        found = fields(j)
        sums: dict[int, tuple] = {}
        for m in batch:
            key = id(found[m.qc])
            if key not in sums:
                depth, largest = pairs.scale_depth(found[m.qc], matrix)
                sums[key] = (StormSums(depth, basin, batch[0].link.boundaries), largest)
            m.add(j, *sums[key], months[j], placements)
        progress.count((storms + j + 1) * width, 2 * storms * width)
    for m in batch:
        m.save(study, labels, months, pairs.cells, placements)
        for output in m.outputs():
            print(f"[{output}] done {time.perf_counter() - started:.0f} s", flush=True)


def measure_windows(context: tuple, batch: list[Measure], steps: int, progress, width: int) -> None:
    """Measure a batch of measures of a catalog of storm groups, every grid of the batch read from one decode of each block a pass."""
    study, header, grid, shape, subs, row_shift, column_shift, matrix, labels, basin, storms, placements, months = context
    started = time.perf_counter()
    grids = by_grid(batch)
    pairs = {name: CriticalWindows(study, grid, subs, load_normal(study, name, shape), False, row_shift, column_shift, steps) for name in grids}
    first = next(iter(pairs.values()))
    patches = qaqc_patches(study) if any(m.qc for m in batch) else {}
    arange = np.arange(placements)

    def totals(j: int, block: np.ndarray) -> tuple[dict[bool, np.ndarray], bool]:
        """Return T of every window, uncorrected and corrected, as the batch reads them, and whether the storm is patched.

        The key is whether a measure reads the patched totals: an unpatched storm's corrected totals are its uncorrected ones.
        """
        patch = patches.get(j)
        out = {False: first.window_fields(block)} if patch is None or any(not m.qc for m in batch) else {}
        if patch is not None and any(m.qc for m in batch):
            out[True] = first.window_fields(block, patch)
        return out, patch is not None

    def by_totals(ms: list[Measure], patched: bool) -> dict[bool, list[Measure]]:
        """Return a grid's measures by the totals they read."""
        out: dict[bool, list[Measure]] = {}
        for m in ms:
            out.setdefault(m.qc and patched, []).append(m)
        return out

    for j, _storm, block in catalog_blocks(study.catalog):
        found, patched = totals(j, block)
        for name, ms in grids.items():
            for which, readers in by_totals(ms, patched).items():
                field = pairs[name].divide(found[which])
                depths = pairs[name].basin_depths(field)
                del field
                start = choose_windows(depths)
                depth, start = depths[start, arange], start.astype(np.int16)
                del depths
                for m in readers:
                    m.arrays.append(depth)
                    m.starts.append(start)
        del found
        progress.count((j + 1) * width, 2 * storms * width)
    study.work.mkdir(parents=True, exist_ok=True)
    for m in batch:
        m.starts = np.stack(m.starts)
        temporary = study.work / f"{m.stem}-windows.tmp.npy"
        np.save(temporary, m.starts)
        temporary.replace(windows_path(study, m.stem))
        m.fit(study, header, row_shift, column_shift, grid.cell_width / 1000.0, labels, placements)
        _report_basin_pass(m, started, storms, placements, labels, steps)
    for j, _storm, block in catalog_blocks(study.catalog):
        found, patched = totals(j, block)
        for name, ms in grids.items():
            for which, readers in by_totals(ms, patched).items():
                field = pairs[name].divide(found[which])
                sums: dict[bytes, tuple] = {}
                for m in readers:
                    key = m.starts[j].tobytes()
                    if key not in sums:
                        depths, largest = pairs[name].subbasin_depths(field, m.starts[j])
                        sums[key] = (StormSums(matrix @ depths, basin, batch[0].link.boundaries), largest * pairs[name].gain)
                    m.add(j, *sums[key], months[j], placements)
                del field, sums
        del found
        progress.count((storms + j + 1) * width, 2 * storms * width)
    for m in batch:
        m.save(study, labels, months, first.cells, placements)
        for output in m.outputs():
            print(f"[{output}] done {time.perf_counter() - started:.0f} s", flush=True)


def phase_measure(study: SstStudy, variant: str, qc: bool = False, rate: float | str | None = None, progress=NO_PROGRESS) -> int:
    """Run the basin pass and the scale pass of one variant and write ``<variant>[-qc][-l<rate>|-counted].npz``.

    Parameters
    ----------
    study : SstStudy
        The study.
    variant : str
        The normal grid, ``source`` for the catalog as found.
    qc : bool, optional
        Whether to read the QA/QC corrections.
    rate : float or str or None, optional
        A fixed arrival rate, storms a year; ``COUNTED`` for the counted rate; None for the calibrated rates.
    progress : Progress, optional
        Counts two passes of the catalog's storms.

    Returns
    -------
    int
        0.
    """
    return phase_measures(study, [(variant, qc, rate)], progress)


def phase_points(study: SstStudy, variant: str, qc: bool = False, progress=NO_PROGRESS) -> int:
    """Write the exact depth bins of every watershed cell, exposure law: the point curves of the reduction factors.

    Writes ``<variant>[-qc]-points.npz``; a catalog of storm groups reads the measure's window starts.

    Parameters
    ----------
    study : SstStudy
        The study.
    variant : str
        The normal grid, ``source`` for the catalog as found.
    qc : bool, optional
        Whether to read the QA/QC corrections.
    progress : Progress, optional
        Counts the catalog's storms.

    Returns
    -------
    int
        0.
    """
    return phase_points_and_timing(study, [(variant, qc)], timing=False, progress=progress)


def phase_points_and_timing(study: SstStudy, grids: list[tuple[str, bool]], timing: bool = True, progress=NO_PROGRESS) -> int:
    """Write every ``(grid, qc)``'s ``<grid>[-qc]-points.npz`` and, with ``timing``, the hyetographs, in one pass of a catalog of storm groups.

    Each file holds what ``phase_points`` and ``phase_timing`` alone write. A catalog of whole blocks reads each grid's totals in turn; a
    catalog of storm groups decodes each block once for every grid and the hyetographs. ``progress`` counts a pass of every grid, and one
    for the hyetographs, as ``run`` does.
    """
    header, grid = load_grid(study)
    shape = (grid.rows, grid.columns)
    _names, subs, row_shift, column_shift = geometry(study, grid)
    storms, placements = len(header.storms), row_shift.size
    steps = critical_steps(header.storms, study.recipe.critical_duration_hours)
    exposure = np.array([1.0 / s.exposure_years for s in header.storms])
    q = exposure / exposure.sum()
    started = time.perf_counter()
    total = storms * (len(grids) + timing)

    def tally(mass: np.ndarray, j: int, chunks) -> None:
        """Add storm ``j``'s depth bins at each cell: ``depth_bins`` in place on the chunk, which is the chunk's own copy."""
        for chosen, depths in chunks:
            np.divide(depths, BIN_IN, out=depths)
            np.ceil(depths, out=depths)
            bins = depths.astype(np.int64)
            if bins.max(initial=0) > BINS:
                raise ValueError(f"A depth above {(bins.max() - 1) * BIN_IN:g} in exceeds the {BINS * BIN_IN} in the bins hold.")
            bins += np.arange(chosen.stop - chosen.start)[:, None] * (BINS + 1)
            counts = np.bincount(bins.ravel(), minlength=(chosen.stop - chosen.start) * (BINS + 1))
            add_sparse(mass[chosen], q[j] / placements, counts)

    def save(name: str, cells: np.ndarray, mass: np.ndarray) -> None:
        np.savez_compressed(study.work / f"{name}-points.npz", cells=cells, mass=mass)
        print(f"[{name} points] done {time.perf_counter() - started:.0f} s", flush=True)

    if steps is None:
        for k, (name, qc) in enumerate(grids):
            pairs = WholeBlocks(study, grid, subs, load_normal(study, name, shape), qc, row_shift, column_shift)
            mass = np.zeros((pairs.cells.size, BINS + 1))
            for j in range(storms):
                tally(mass, j, pairs.cell_chunks(pairs.field(j)))
                progress.count(k * storms + j + 1, total)
            save(f"{name}-qc" if qc else name, pairs.cells, mass)
        if timing:
            phase_timing(study, Offset(progress, len(grids) * storms, total))
        return 0
    pairs = {(name, qc): CriticalWindows(study, grid, subs, load_normal(study, name, shape), qc, row_shift, column_shift, steps)
             for name, qc in grids}
    for (name, qc), p in pairs.items():
        p.starts = load_windows(study, f"{name}-qc" if qc else name, storms, placements)
    first = next(iter(pairs.values()))
    masses = {key: np.zeros((first.cells.size, BINS + 1)) for key in pairs}
    patches = qaqc_patches(study) if any(qc for _, qc in grids) else {}
    hyetographs = HyetographPass(study, header, grid, subs, row_shift, column_shift, steps) if timing else None
    for j, storm, block in catalog_blocks(study.catalog):
        totals = {}
        for (name, qc), p in pairs.items():
            which = qc and j in patches
            if which not in totals:
                totals[which] = first.window_fields(block, patches[j] if which else None)
            tally(masses[(name, qc)], j, p.cell_chunks(p.divide(totals[which]), p.starts[j]))
        if hyetographs is not None:
            hyetographs.add(j, storm, block)
        progress.count((j + 1) * (len(grids) + timing), total)
    for (name, qc), mass in masses.items():
        save(f"{name}-qc" if qc else name, first.cells, mass)
    if hyetographs is not None:
        hyetographs.save()
    return 0


class HyetographPass:
    """Each storm's hourly basin hyetograph at its deepest and its median placement (source catalog), a storm at a time.

    A storm of fewer hours than the hyetograph is zero after its last; with windows, the hyetograph is the placement's window.
    """

    def __init__(self, study: SstStudy, header, grid, subs: list, row_shift: np.ndarray, column_shift: np.ndarray, steps: int | None) -> None:
        self.study, self.row_shift, self.column_shift, self.steps = study, row_shift, column_shift, steps
        with np.load(study.work / "source-qc.npz") as measure:
            self.placements = (measure["best_placement"], measure["median_placement"])
        cells, self.weights = subs[-1]
        self.rows, self.columns = np.divmod(cells, grid.columns)
        if steps is None:
            self.out = np.zeros((len(header.storms), 2, max(HOURS, *(s.steps for s in header.storms))))
            self.windows = None
        else:
            self.out = np.zeros((len(header.storms), 2, steps))
            self.windows = load_windows(study, "source-qc", len(header.storms), row_shift.size)

    def add(self, j: int, storm, block: np.ndarray) -> None:
        """Add storm ``j``'s two hyetographs from its block."""
        rows, columns, weights, out = self.rows, self.columns, self.weights, self.out
        for k, placement in enumerate((self.placements[0][j], self.placements[1][j])):
            moved = (rows + self.row_shift[placement], columns + self.column_shift[placement])
            if self.windows is None:
                out[j, k, :storm.steps] = (block[:, moved[0], moved[1]] @ weights) / weights.sum()
                continue
            hours = block[int(self.windows[j, placement]):int(self.windows[j, placement]) + self.steps]
            out[j, k, :hours.shape[0]] = (hours[:, moved[0], moved[1]] @ weights) / weights.sum()

    def save(self) -> None:
        """Write ``storm_hyetographs.npy``."""
        np.save(self.study.work / "storm_hyetographs.npy", self.out)


def phase_timing(study: SstStudy, progress=NO_PROGRESS) -> int:
    """Write each storm's hourly basin hyetograph at its deepest and its median placement (source catalog).

    A storm of fewer hours than the hyetograph is zero after its last; with windows, the hyetograph is the placement's window.
    Reads the placements from the ``source-qc`` measure and writes ``storm_hyetographs.npy``.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress, optional
        Counts the catalog's storms.

    Returns
    -------
    int
        0.
    """
    header, grid = load_grid(study)
    _names, subs, row_shift, column_shift = geometry(study, grid)
    steps = critical_steps(header.storms, study.recipe.critical_duration_hours)
    hyetographs = HyetographPass(study, header, grid, subs, row_shift, column_shift, steps)
    for j, storm, block in catalog_blocks(study.catalog):
        hyetographs.add(j, storm, block)
        progress.count(j + 1, len(header.storms))
    hyetographs.save()
    return 0


def variant_parts(variant: str) -> tuple[str, bool, float | str | None]:
    """Return a measure's grid, whether it reads the corrected totals, and its fixed rate, ``COUNTED``, or None for the calibrated rate.

    Parameters
    ----------
    variant : str
        The measure's name, ``<grid>[-qc][-l<rate>|-counted]``; a fixed or counted rate comes only after ``-qc``.

    Returns
    -------
    tuple
        The grid, whether it reads the corrections, and its rate.
    """
    if variant.endswith(f"-qc-{COUNTED}"):
        return variant.removesuffix(f"-qc-{COUNTED}"), True, COUNTED
    head, _, rate = variant.partition("-qc-l")
    if rate:
        return head, True, float(rate)
    return variant.removesuffix("-qc"), variant.endswith("-qc"), None


def measure_variants(study: SstStudy) -> list[str]:
    """Return the study's measures, in the order the tables' seeded draws read them.

    The resolved grid and the catalog as found, before and after QA/QC; the AORC grids with their odd and even years for the stability
    test; and the resolved grid at the sensitivity rate, and at the recipe's fixed or counted rate if it has one.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    list of str
        The measures' names, each once.
    """
    grid = stored_grid(resolved_grid(study))
    names = ["source", grid, "source-qc", f"{grid}-qc"]
    for aorc in AORC_GRIDS:
        if (study.normals / f"{aorc}.npz").exists():
            names += [f"{aorc}-qc", f"{aorc}-odd-qc", f"{aorc}-even-qc"]
    names.append(f"{grid}-qc-l{SENSITIVITY_RATE:g}")
    if study.recipe.arrival_rate:
        names.append(f"{grid}-qc-l{study.recipe.arrival_rate:g}")
    if study.recipe.arrivals.rate == COUNTED:
        names.append(f"{grid}-qc-{COUNTED}")
    return list(dict.fromkeys(names))


def point_grids(study: SstStudy) -> list[str]:
    """Return the grids of the corrected point curves.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    list of str
        ``source``, the resolved grid and the AORC grids the study has, each once.
    """
    return list(dict.fromkeys(["source", stored_grid(resolved_grid(study)), *(g for g in AORC_GRIDS if (study.normals / f"{g}.npz").exists())]))


def run_totals(study: SstStudy, progress) -> None:
    """Run the ``totals`` step: the storms' whole-block totals and hourly screen, after refusing a critical duration the catalog cannot supply.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress
        Counts the catalog's storms.
    """
    header, _ = load_grid(study)
    catalog_duration_check(study, header.storms)
    critical_steps(header.storms, study.recipe.critical_duration_hours)
    phase_totals(study, progress)


def run(study: SstStudy, progress) -> None:
    """Run the ``measure`` step: every measure in one pass of the catalog a batch, then the point curves and the timing in one more.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress
        Counts two passes of the storms per measure, one per point grid and one for the timing.
    """
    from stochastics.catalog.blob import read_blob_header

    storms = len(read_blob_header(study.catalog).storms)
    variants, grids = measure_variants(study), point_grids(study)
    total = 2 * storms * len(variants) + storms * len(grids) + storms
    phase_measures(study, [variant_parts(v) for v in variants], Offset(progress, 0, total))
    phase_points_and_timing(study, [(grid, True) for grid in grids], timing=True, progress=Offset(progress, 2 * storms * len(variants), total))
