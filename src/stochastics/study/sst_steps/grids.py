"""The AORC normal grids of the catalog at the critical duration, from the record's cell maxima of ``stack.py``.

The Atlas 14 grid of ``normal.py`` reads an external frequency atlas; this grid reads the AORC period
of record itself, which the conformance study takes as the truth, at the frequent end the SST must reproduce.

- **Screen.** A cell's annual maximum above ``SPECKLE_RATIO`` times the median of its ``SPECKLE_CELLS`` neighbourhood takes
  that median: AORC holds isolated 1-km spikes (2024-06-10 reaches 47 in in an hour, with neighbours under 2 in), and one
  such value in 45 years would enter the cell's fit. The replaced cells are counted per year in ``normal_grids.json``.
- **Cell estimate.** The GEV of each cell's 1980-2024 maxima by L-moments (RMC.Numerics ``Statistics.LinearMoments`` and
  ``GeneralizedExtremeValue``), read at AEP 1/ARI. A 45-year single-cell depth still carries one storm's footprint.
- **Smoothing.** A Gaussian filter over the cells holding a record (normalized by the weight that landed on such cells),
  so no single storm's footprint is stamped onto every transposed field. Its width is chosen per study by a split-year
  test at the sub-basins: each width of ``SMOOTH_LADDER_KM`` smooths the odd years' grid, which is compared over every
  sub-basin mask with the even years' unsmoothed grid, and the other way round; the width whose ratios spread least across
  the sub-basins is kept. Too wide a filter flattens an orographic gradient the sub-basins hold (a 35 km mountain basin
  loses a near 2:1 lowland-upland contrast at 40 km); too narrow a one keeps the halves' sampling noise. A study with
  fewer than ``MIN_SUBBASINS`` sub-basins keeps ``SMOOTH_KM``. Halves of the record are noisier than the whole, so the
  test leans toward wider filters than the full record needs. A recipe that states a width (``normal_grid.smoothing``)
  takes it instead of the test. The width is one per study: the 2-year grid, written first, runs the test, and the 10-year
  grid, the mean grid and the recipe's own return period take its width (``study_width``).
- **Return period.** The mean always, and the 2-year and 10-year grids (``AORC_SET``) where the record holds their return
  periods; the recipe's own AORC return period too when it is neither. A return period longer than the record's years
  is refused: the record does not hold it.
- **Gaps.** Cells with no record take the nearest record cell (``normal.py``'s rule).
- **Statistic.** ``statistic="mean"`` writes the cell's mean annual maximum (``aorc-mean``) in place of a frequency depth: the
  first L-moment, the index of the index-flood method (Dalrymple 1960; Hosking and Wallis 1997, section 1.3). No GEV is fitted
  and no AEP is assumed; the grid records the statistic ``mean-annual-maximum``.
- **Stability.** The same grid from the odd and from the even years (``aorc-2-odd``, ``aorc-10-even``, ``aorc-mean-even`` and so
  on), a test of how much of the grid is the 45-year sample, for each grid of ``AORC_SET``. A quantile grid's halves are written
  only when each half holds its return period, so no half reads a quantile beyond its own years.

Writes ``aorc-<ari>[-odd|-even].npz`` (``values``, ``raw``; rows x columns, inches) in the study's normal grids for
``measure.py``, ``normal_grids.json`` among its tables, and ``cell_stats.npz`` in its work folder: each cell's mean annual maximum, L-CV, L-skewness, L-kurtosis and the circular mean and concentration
of its maxima's dates, the input of the domain homogeneity maps.
"""

from __future__ import annotations

import json

import numpy as np

from stochastics.study.sst_steps.common import NO_PROGRESS
from stochastics.study.sst_study import SstStudy

__all__ = [
    "AORC_SET", "MIN_SUBBASINS", "SMOOTH_KM", "SMOOTH_LADDER_KM", "SPECKLE_CELLS", "SPECKLE_RATIO", "STABILITY_ARIS", "choose_width", "circular_season", "despeckle",
    "gev_quantile", "l_moment_table", "load_stack", "mask_means", "smooth", "split_year_spread", "stack_complete", "study_width",
    "subbasin_masks", "write_grids",
]

SCRIPT = "stochastics.study.sst_steps.grids"

SMOOTH_KM = 40.0
"""The Gaussian filter's standard deviation where the split-year test cannot run, and the widest it tries."""

SMOOTH_LADDER_KM = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0)
"""The widths the split-year test tries; 0 is the record's cells as they are, gaps from the nearest."""

MIN_SUBBASINS = 3
"""The fewest sub-basins the split-year test reads a spread across."""

SPECKLE_RATIO = 2.5
SPECKLE_CELLS = 7
"""The screen of the annual maxima: the ratio to the neighbourhood median that marks a spike, and the window."""


AORC_SET = (("aorc-2", "quantile", 2.0), ("aorc-10", "quantile", 10.0), ("aorc-mean", "mean", 2.0))
"""The AORC grids every study writes, each with its odd and even years' grids: name, statistic and return period (the mean's
is unused)."""

STABILITY_ARIS = tuple(ari for _, statistic, ari in AORC_SET if statistic == "quantile")
"""The return periods whose quantile grids are written with their odd and even years' grids."""

def stack_complete(study: SstStudy) -> bool:
    """Return whether the stack holds every year of the record.

    Parameters
    ----------
    study : SstStudy
        The study; reads its stack folder.

    Returns
    -------
    bool
        True when ``ams_<year>.npz`` exists for every year of the study's record.
    """
    return all((study.stack / f"ams_{y}.npz").exists() for y in range(study.years[0], study.years[1] + 1))


def load_stack(study: SstStudy, years: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the maxima (years x rows x columns), their end hours and the year numbers.

    Parameters
    ----------
    study : SstStudy
        The study; reads ``ams_<year>.npz`` in its stack folder.
    years : tuple of int, optional
        The first and last years. Default the study's.

    Returns
    -------
    depth : numpy.ndarray
        Each cell's annual maximum over the critical duration, inches, years x rows x columns.
    hour : numpy.ndarray
        The end hour of each maximum, years x rows x columns.
    numbers : numpy.ndarray
        The years.
    """
    years = years or study.years
    numbers = np.arange(years[0], years[1] + 1)
    depth, hour = [], []
    for year in numbers.tolist():
        with np.load(study.stack / f"ams_{year}.npz") as data:
            depth.append(data["ams_in"])
            hour.append(data["end_hour"])
    return np.stack(depth), np.stack(hour), numbers


def despeckle(depth: np.ndarray) -> tuple[np.ndarray, int]:
    """Return a year's cell maxima with isolated spikes replaced by the neighbourhood median, and how many.

    Parameters
    ----------
    depth : numpy.ndarray
        One year's cell maxima, rows x columns, inches; NaN where a cell holds no record.

    Returns
    -------
    depth : numpy.ndarray
        The maxima with each cell above ``SPECKLE_RATIO`` times the median of its ``SPECKLE_CELLS`` window set to that
        median; gaps are filled from the nearest cell for the median only.
    replaced : int
        The number of cells replaced.
    """
    from scipy import ndimage

    known = np.isfinite(depth)
    nearest = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    median = ndimage.median_filter(depth[tuple(nearest)], size=SPECKLE_CELLS, mode="nearest")
    spike = known & (depth > SPECKLE_RATIO * median)
    return np.where(spike, median, depth), int(spike.sum())


def l_moment_table(sample: np.ndarray):
    """Return ``(cells, 4)`` L-moments (l1, l2, t3, t4) of ``(n, cells)`` samples by Numerics, NaN for a broken record.

    Parameters
    ----------
    sample : numpy.ndarray
        Each cell's annual maxima, ``(n, cells)``.

    Returns
    -------
    numpy.ndarray
        Each cell's sample L-moments, ``(cells, 4)``; NaN for a cell with a missing value or no positive maximum.
    """
    from pynumerics.statistics import linear_moments

    out = np.full((sample.shape[1], 4), np.nan)
    for k in range(sample.shape[1]):
        values = sample[:, k]
        if np.isfinite(values).all() and values.max() > 0:
            out[k] = linear_moments(values)
    return out


def gev_quantile(moments: np.ndarray, aep: float) -> np.ndarray:
    """Return the GEV depth at an AEP from ``(cells, 4)`` L-moments (Numerics ``GeneralizedExtremeValue``).

    Parameters
    ----------
    moments : numpy.ndarray
        Each cell's L-moments, ``(cells, 4)``, as ``l_moment_table`` returns them.
    aep : float
        The annual exceedance probability.

    Returns
    -------
    numpy.ndarray
        Each cell's GEV quantile at non-exceedance 1 - aep, in the sample's units; NaN where the moments are NaN.
    """
    from pynumerics.distributions import GeneralizedExtremeValue

    out = np.full(moments.shape[0], np.nan)
    gev = GeneralizedExtremeValue()
    for k in np.flatnonzero(np.isfinite(moments[:, 0])):
        gev.set_parameters(GeneralizedExtremeValue.parameters_from_linear_moments(moments[k]))
        out[k] = gev.inverse_cdf(1.0 - aep)
    return out


def smooth(values: np.ndarray, sigma_cells: float) -> np.ndarray:
    """Return the normalized Gaussian filter of a grid over its finite cells; gaps take the nearest filtered cell.

    Parameters
    ----------
    values : numpy.ndarray
        The grid, rows x columns; NaN marks a gap.
    sigma_cells : float
        The filter's standard deviation, cells; 0 leaves the finite cells as they are.

    Returns
    -------
    numpy.ndarray
        The filtered grid, each finite cell divided by the filter weight that landed on finite cells, every gap filled.
    """
    from scipy import ndimage

    known = np.isfinite(values)
    weight = ndimage.gaussian_filter(known.astype(float), sigma_cells, mode="constant")
    filled = ndimage.gaussian_filter(np.where(known, values, 0.0), sigma_cells, mode="constant")
    result = np.where(known, filled / np.where(weight > 0, weight, 1.0), np.nan)
    nearest = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    return result[tuple(nearest)]


def subbasin_masks(study: SstStudy) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return each sub-basin mask's cells and weights; none for a basin-only study.

    Parameters
    ----------
    study : SstStudy
        The study; reads its geometry file.

    Returns
    -------
    list of tuple
        Each sub-basin's flat cell indices (int64) and mask weights (float); empty when the geometry file is missing or
        holds only the whole basin.
    """
    from stochastics.study.sst_steps.geometry import WHOLE_BASIN

    if not study.geometry.exists():
        return []
    with np.load(study.geometry) as data:
        names = [str(n) for n in data["names"]]
        if names == [WHOLE_BASIN]:
            return []
        return [(data[f"sub{i}_cells"].astype(np.int64), data[f"sub{i}_weights"].astype(float)) for i in range(len(names))]


def mask_means(field: np.ndarray, masks: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Return a grid's weighted mean over each mask, over the cells that hold a value.

    Parameters
    ----------
    field : numpy.ndarray
        The grid, rows x columns.
    masks : list of tuple
        Each mask's flat cell indices and weights.

    Returns
    -------
    numpy.ndarray
        The weighted mean of each mask's finite cells.
    """
    out = np.empty(len(masks))
    for k, (cells, weights) in enumerate(masks):
        values = field.flat[cells]
        known = np.isfinite(values)
        out[k] = (values[known] * weights[known]).sum() / weights[known].sum()
    return out


def split_year_spread(odd: np.ndarray, even: np.ndarray, masks: list[tuple[np.ndarray, np.ndarray]], km: float) -> float:
    """Return the held-out spread at one width: each half's smoothed grid over each mask against the other half's cells.

    The ratio's standard deviation across the masks, after dividing by its mean (a level is the rate's to set), averaged
    over the two directions.

    Parameters
    ----------
    odd : numpy.ndarray
        The odd years' unsmoothed grid, rows x columns.
    even : numpy.ndarray
        The even years' unsmoothed grid, rows x columns.
    masks : list of tuple
        Each sub-basin mask's flat cell indices and weights.
    km : float
        The filter's width, km; the filter's standard deviation is ``km / 4`` cells.

    Returns
    -------
    float
        The mean of the two directions' relative standard deviations of the ratio across the masks.
    """
    spreads = []
    for built, held_out in ((odd, even), (even, odd)):
        ratio = mask_means(smooth(built, km / 4.0), masks) / mask_means(held_out, masks)
        spreads.append(float((ratio / ratio.mean()).std()))
    return float(np.mean(spreads))


def choose_width(odd: np.ndarray, even: np.ndarray, masks: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, dict[str, float]]:
    """Return the smoothing width the split-year test keeps and each width's spread; ``SMOOTH_KM`` when it cannot run.

    A tie keeps the wider filter.

    Parameters
    ----------
    odd : numpy.ndarray
        The odd years' unsmoothed grid, rows x columns.
    even : numpy.ndarray
        The even years' unsmoothed grid, rows x columns.
    masks : list of tuple
        Each sub-basin mask's flat cell indices and weights.

    Returns
    -------
    width : float
        The kept width, km: the ``SMOOTH_LADDER_KM`` entry of least spread, or ``SMOOTH_KM`` with fewer than
        ``MIN_SUBBASINS`` masks.
    spreads : dict of str to float
        Each tried width's spread, keyed by the width's text and rounded to six decimals; empty when the test cannot run.
    """
    if len(masks) < MIN_SUBBASINS:
        return SMOOTH_KM, {}
    spreads = {km: split_year_spread(odd, even, masks, km) for km in SMOOTH_LADDER_KM}
    best = min(spreads, key=lambda km: (spreads[km], -km))
    return best, {f"{km:g}": round(value, 6) for km, value in spreads.items()}


def circular_season(hours: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the circular mean day of year (0-365) and the concentration (0-1) of ``(years, cells)`` end hours.

    Parameters
    ----------
    hours : numpy.ndarray
        Each year's end hour of each cell's maximum, hours of the year, ``(years, cells)``; a year is taken as 8760 hours.

    Returns
    -------
    mean_day : numpy.ndarray
        Each cell's circular mean day of year.
    concentration : numpy.ndarray
        Each cell's mean resultant length: 1 when every maximum falls on the same date, near 0 when they spread round the year.
    """
    angle = 2.0 * np.pi * hours / 8760.0
    c, s = np.cos(angle).mean(axis=0), np.sin(angle).mean(axis=0)
    return (np.arctan2(s, c) % (2.0 * np.pi)) * 365.0 / (2.0 * np.pi), np.hypot(c, s)


def study_width(study: SstStudy) -> float | None:
    """Return the smoothing width the study's 2-year grid kept, which every other AORC grid of the study shares.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    float or None
        The 2-year grid's ``smooth_km`` in ``normal_grids.json``; None before that grid is written.
    """
    path = study.tables / "normal_grids.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text("utf-8")).get("grids", {}).get("aorc-2")
    return None if record is None else float(record["smooth_km"])


def write_grids(study: SstStudy, ari: float = 2.0, statistic: str = "quantile", years: tuple[int, int] | None = None, progress=NO_PROGRESS) -> None:
    """Write one statistic's normal grids and the cell statistics.

    Parameters
    ----------
    study : SstStudy
        The study.
    ari : float, optional
        The return period of a ``quantile`` grid. Default 2 years.
    statistic : str, optional
        ``quantile``, the GEV depth at AEP 1/ARI, or ``mean``, the cell's mean annual maximum.
    years : tuple of int, optional
        The first and last years. Default the study's.
    progress : Progress, optional
        Counts the grids.

    Raises
    ------
    ValueError
        If a ``quantile`` grid's return period is longer than the record's years.
    """
    from pynumerics import initialize

    if statistic == "quantile" and ari > (years or study.years)[1] - (years or study.years)[0] + 1:
        span = (years or study.years)[1] - (years or study.years)[0] + 1
        raise ValueError(f"An AORC grid reads its return period off the record's {span} years; {ari:g} years is beyond them. Choose "
                         f"normal_grid.return_period of at most {span} years, or Atlas 14.")
    initialize()
    depth, hour, years = load_stack(study, years)
    shape = depth.shape[1:]
    cleaned = [despeckle(field) for field in depth]
    depth = np.stack([field for field, _ in cleaned])
    replaced = {int(y): count for y, (_, count) in zip(years, cleaned, strict=True)}
    sample = depth.reshape(depth.shape[0], -1)
    moments = l_moment_table(sample)
    aep = 1.0 / ari
    label = "aorc-mean" if statistic == "mean" else f"aorc-{ari:g}"
    records = {}
    sets = {label: np.ones(years.size, bool)}
    shorter_half = min(int(np.sum(years % 2 == 1)), int(np.sum(years % 2 == 0)))
    if statistic == "mean" or (ari in STABILITY_ARIS and ari <= shorter_half):
        sets[f"{label}-odd"] = years % 2 == 1
        sets[f"{label}-even"] = years % 2 == 0
    raws = {}
    for name, chosen in sets.items():
        table = moments if chosen.all() else l_moment_table(sample[chosen])
        raws[name] = (table[:, 0] if statistic == "mean" else gev_quantile(table, aep)).reshape(shape)
    halves = (raws.get(f"{label}-odd"), raws.get(f"{label}-even"))
    stated = study.recipe.normal_grid.smoothing
    if stated != "split-year":
        width, spreads, rule = float(stated), {}, "fixed by the recipe's normal_grid.smoothing"
    elif label != "aorc-2" and (chosen := study_width(study)) is not None:
        width, spreads, rule = chosen, {}, "the 2-year grid's split-year width, one width for the study"
    else:
        width, spreads = choose_width(*halves, subbasin_masks(study)) if halves[0] is not None else (SMOOTH_KM, {})
        rule = ("split-year test at the sub-basins" if spreads else
                f"fixed: fewer than {MIN_SUBBASINS} sub-basins" if halves[0] is not None else "fixed: no 2-year grid's width to share")
    study.normals.mkdir(parents=True, exist_ok=True)
    for done, (name, chosen) in enumerate(sets.items()):
        raw = raws[name]
        values = smooth(raw, width / 4.0)
        np.savez(study.normals / f"{name}.npz", values=values, raw=raw)
        records[name] = {"statistic": statistic, "ari_years": None if statistic == "mean" else ari, "years": years[chosen].tolist(), "smooth_km": width,
                         "smooth_rule": rule, "smooth_spread": spreads,
                         "gap_cells": int((~np.isfinite(raw)).sum()), "min_in": float(np.nanmin(values)),
                         "max_in": float(np.nanmax(values)), "median_in": float(np.nanmedian(values))}
        progress.count(done + 1, len(sets))
    mean_day, concentration = circular_season(hour.reshape(hour.shape[0], -1))
    study.work.mkdir(parents=True, exist_ok=True)
    np.savez(study.work / "cell_stats.npz", mean=moments[:, 0].reshape(shape), l_cv=(moments[:, 1] / moments[:, 0]).reshape(shape),
             l_skew=moments[:, 2].reshape(shape), l_kurt=moments[:, 3].reshape(shape), mean_day=mean_day.reshape(shape),
             concentration=concentration.reshape(shape))
    out = study.tables / "normal_grids.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        records = {**json.loads(out.read_text("utf-8"))["grids"], **records}
    out.write_bytes((json.dumps({"generator": SCRIPT, "estimator": "GEV by L-moments (RMC.Numerics), Gaussian filter",
                                 "grids": records, "speckle_ratio": SPECKLE_RATIO, "speckle_cells": SPECKLE_CELLS,
                                 "spikes_replaced": replaced}, indent=1, sort_keys=True) + "\n").encode("utf-8"))
