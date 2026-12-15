"""The catalog limits of the SST rainfall curves: the bootstrap and jackknife of Stochastics' exact rainfall curve, built once per scale.

``uncertainty.method`` ``bootstrap`` or ``jackknife`` replaces the interval (storm-rate or annual-beta) of ``bands.csv`` (and the ``inside_band`` share of
``gof.csv``) with the limits of ``stochastics.uncertainty``'s estimators: ``CompleteYearRainfallBootstrap`` (the n-out-of-n bootstrap of
the catalog's complete observed years) and, behind ``uncertainty.experimental``, ``CircularYearRainfallJackknife`` (the circular
delete-5 jackknife, which fails its coverage checks). Both take an ``ExactRainfallFrequencyCurve``. The step builds one per scale and
storm law:

1. the catalog (``stochastics.catalog.blob.load_blob``, memory-mapped) at the law's rate (``with_arrival_rate``), carrying the seasonal
   law's selection weights (``with_selection_weights``) under that law, bound to its observation history: every year of
   ``observation.years`` declared complete, water years from ``observation.start_month`` (October by default), with partial years
   from the declared observed span (``ObservationSettings``);
2. the scale's ``TranspositionDepthTable`` from the measure's own pair depths at that scale (``measure.scale_depths``, one more pass of
   the catalog per grid), each pair carrying its storm's mass under the law over the measure's placements, which is the measure's mass;
   the curve carries the recipe's count law (``arrivals.process``, the link of ``links.study_link``) and each pair's basin depth, which
   classes the pairs of the water-year-coupled law and places them against the seasonal threshold;
3. the curve, checked against the measure: its annual exceedance at every bin edge equals the measure's through the same link
   (``links.AnnualLink.aep``) to 1e-12, or the step stops.

The estimators annualize at the law's rate under the ``scale_catalog_rate`` policy (the run's rate is calibrated, counted or fixed, never
the catalog's record count). Each replicate reads the count law and the storm law under the recipe's policies
(``uncertainty.count_law``, ``uncertainty.selection_weights``, both ``refit`` unless stated): ``refit`` re-estimates the count law and the
seasonal weights on the replicate's years from the record's basin storms (``climatology/basin_storms.csv``, water year ``y`` paired with
the history's calendar year ``y``), ``fixed-shape`` and ``fixed`` hold them (a conditional band). The bootstrap's quantiles are read in one
batch (``CompleteYearRainfallBootstrap.run_quantiles``). ``limits.json`` records the method, its qualification, the replicates, the history,
the policies and every curve's fingerprint and law.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from stochastics.study.sst_steps.common import omit, read_commented_csv

__all__ = ["CONFIDENCE", "RATE_POLICY", "REPLICATES", "CatalogLimits", "basin_curve", "bootstrap_limits", "check_curve",
           "curve_laws", "exact_curve", "jackknife_limits", "observation_history", "record", "run", "scale_mask", "seasonal_identity"]

REPLICATES = 1000
"""The bootstrap replicates."""

CONFIDENCE = 0.90
"""The two-sided level of the limits: the 5 and 95 % points, as the intervals' by default."""

RATE_POLICY = "scale_catalog_rate"
"""The estimators' rate contract: the run's rate fixed relative to the catalog's count rate, never re-estimated per replicate."""

TOLERANCE = 1e-12
"""The largest difference of the exact curve's AEP from the measure's at a bin edge."""


@dataclass
class CatalogLimits:
    """The catalog limits of a run, by variant, storm law and scale.

    Parameters
    ----------
    method : str
        ``bootstrap`` or ``jackknife``.
    record : dict
        What ``limits.json`` records.
    rows : dict, optional
        ``(variant, law, scale)`` to ``(aeps, lower, upper)``, the AEPs descending.
    """

    method: str
    record: dict
    rows: dict = field(default_factory=dict)

    @property
    def header_line(self) -> str:
        """The line that names the limits and their policies in a table's header."""
        name = "complete-year bootstrap (CompleteYearRainfallBootstrap)" if self.method == "bootstrap" else \
            "circular delete-5 jackknife (CircularYearRainfallJackknife, experimental)"
        return (f"limits: the {name} of Stochastics' exact rainfall curve at each scale, {round(100 * CONFIDENCE)} % two-sided, "
                f"{self.record['qualification']}; count law {self.record['count_law']['family']}, "
                f"{self.record['count_law']['policy'] if self.record['count_law']['family'] != 'poisson' else 'Poisson'} in each "
                f"replicate; seasonal weights {self.record['selection_weights']} in each replicate")

    def limits(self, variant: str, law: str, scale: str, aeps: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Return the limits at AEPs, or None where the run has none (a scale without a record).

        Parameters
        ----------
        variant, law, scale : str
            The curve.
        aeps : numpy.ndarray
            AEPs the limits were computed at.

        Returns
        -------
        tuple of numpy.ndarray or None
            The lower and upper depths, inches.
        """
        found = self.rows.get((variant, law, scale))
        if found is None:
            return None
        grid, lower, upper = found
        index = {float(a): i for i, a in enumerate(grid)}
        at = [index[float(a)] for a in np.asarray(aeps, dtype=float)]
        return lower[at], upper[at]


def _settings(study: Any) -> Any:
    """Return the study's observation settings, or their defaults."""
    from stochastics.study.sst_study import ObservationSettings

    return study.observation or ObservationSettings()


def observation_history(study: Any, catalog: Any) -> Any:
    """Return the catalog's observation history: the complete years of ``observation.years`` and the partial years of its span.

    The years start in ``observation.start_month`` (October, the water year, by default; 1 the calendar year). Every year of
    ``observation.years`` (the study's years by default) is declared complete; when the declared observed span reaches into the year
    before the first or after the last, that year is declared partial over the span's part of it.

    Parameters
    ----------
    study : SstStudy
        The study; its ``observation`` block (``ObservationSettings``), or its defaults.
    catalog : stochastics.catalog.StormCatalog
        The catalog the history binds.

    Returns
    -------
    stochastics.catalog.observation.CatalogObservationHistory
        The history.

    Raises
    ------
    ValueError
        If the observed span starts after the first complete year starts, ends before the last one ends, or observes the whole of
        the year next to them or more (that year is complete: widen ``observation.years``).
    """
    from stochastics.catalog.observation import (
        make_observation_history,
        period_start_ticks,
    )
    from stochastics.identity import dotnet_ticks

    settings = _settings(study)
    month = settings.start_month
    first, last = settings.years or study.years
    source = settings.source_identity or f"{study.setup.record} {study.setup.record_period}"
    support = settings.spatial_support_fingerprint or catalog.rainfall_fingerprint
    evidence = settings.validity_evidence or f"{source}: every cell observed at every step, as declared by study {study.name}"

    def row(year: int, coverage: str = "complete", **window: Any) -> dict:
        return {"year": year, "coverage": coverage, "source_identity": source, "spatial_support_fingerprint": support,
                "validity_evidence": evidence, **window}

    rows = [row(year) for year in range(first, last + 1)]
    if settings.observed_start is not None:
        start = datetime.fromisoformat(settings.observed_start)
        if not period_start_ticks(first - 1, month) < dotnet_ticks(start) <= period_start_ticks(first, month):
            raise ValueError(f"observation.observed_start {settings.observed_start} must fall inside the year before the first "
                             f"complete year {first} (or at its start): a span observing that whole year or more makes it complete; "
                             f"widen observation.years.")
        if dotnet_ticks(start) < period_start_ticks(first, month):
            rows.insert(0, row(first - 1, "partial", observed_start=start,
                               observed_end_exclusive=datetime.fromisoformat(f"{first - 1 if month > 1 else first}-{month:02d}-01")))
    if settings.observed_end_exclusive is not None:
        end = datetime.fromisoformat(settings.observed_end_exclusive)
        if not period_start_ticks(last + 1, month) <= dotnet_ticks(end) < period_start_ticks(last + 2, month):
            raise ValueError(f"observation.observed_end_exclusive {settings.observed_end_exclusive} must fall inside the year after the "
                             f"last complete year {last} (or at its end): a span observing that whole year or more makes it complete; "
                             f"widen observation.years.")
        if dotnet_ticks(end) > period_start_ticks(last + 1, month):
            rows.append(row(last + 1, "partial", observed_start=datetime.fromisoformat(f"{last if month > 1 else last + 1}-{month:02d}-01"),
                            observed_end_exclusive=end))
    return make_observation_history(catalog, rows, start_month=month)


def record(study: Any, link: Any, *, start_month: int | None = None) -> Any:
    """Return the record's basin storms by year, which a replicate refits its count law and seasonal weights to.

    Each storm of ``climatology/basin_storms.csv`` is labelled by the year its last step ends in under the history's start
    month (``observation.start_month``, the October water year by default), as the recipe's count law was fitted; its
    seasonal day is its first step's. The record's years are the history's complete years.

    Parameters
    ----------
    study : SstStudy
        The study.
    link : links.AnnualLink
        The recipe's count law; the water-year-coupled law's class boundaries ride along.
    start_month : int, optional
        The years' first month. Default ``observation.start_month``.

    Returns
    -------
    stochastics.uncertainty.laws.RecordStorms
        The record: its years, each storm's year, basin depth and leap-free day of year.
    """
    from stochastics.transposition.arrivals import water_years_of
    from stochastics.uncertainty.laws import RecordStorms

    from stochastics.study.sst_steps.common import day_of_year

    settings = _settings(study)
    month = settings.start_month if start_month is None else int(start_month)
    first, last = settings.years or study.years
    rows = read_commented_csv(study.climatology / "basin_storms.csv")
    dates = [datetime.fromisoformat(r["first_step_end_utc"].rstrip("Z")) for r in rows]
    # The year is the last step's, as the recipe's count law was fitted (``links.record_storms``, the declustering's
    # ``water_year``): a storm straddling a year boundary counts in the same year here, and a refit on the full record is the
    # law's own. The seasonal day stays the first step's, the measure's seasonal target.
    ends = np.array([datetime.fromisoformat(r["last_step_end_utc"].rstrip("Z")) for r in rows], dtype="datetime64[s]")
    labels = water_years_of(ends, start_month=month) if rows else np.zeros(0, dtype=np.int64)
    kept = (labels >= first) & (labels <= last)
    depths = np.array([float(r["depth_in"]) for r in rows])
    days = day_of_year([d for d, k in zip(dates, kept.tolist(), strict=True) if k])
    return RecordStorms(water_years=np.arange(first, last + 1), storm_water_years=labels[kept], storm_depths=depths[kept],
                        storm_days=days, class_boundaries=link.boundaries or None, start_month=month)


def scale_mask(study: Any, grid: Any, scale: str) -> Any:
    """Return a scale's cell-weight mask: the watershed for the basin, a sub-basin's own, or a gage scale's members summed.

    Parameters
    ----------
    study : SstStudy
        The study; the masks are in its ``geometry`` file and the gage scales in ``scales.csv``.
    grid : stochastics.geometry.grid.Grid
        The catalog grid.
    scale : str
        The scale.

    Returns
    -------
    stochastics.geometry.mask.CellWeightMask
        The mask.
    """
    from stochastics.geometry.mask import CellWeightMask

    from stochastics.study.sst_steps.measure import scale_table
    from stochastics.study.sst_study import BASIN_SCALE

    data = np.load(study.geometry)
    names = [str(n) for n in data["names"]]
    if scale == BASIN_SCALE:
        keys = ["watershed"]
    elif scale in names:
        keys = [f"sub{names.index(scale)}"]
    else:
        keys = [f"sub{names.index(member)}" for member in scale_table(study)[1][scale]]
    weights: dict[int, float] = {}
    for key in keys:
        for cell, w in zip(data[f"{key}_cells"].tolist(), data[f"{key}_weights"].tolist(), strict=True):
            weights[int(cell)] = weights.get(int(cell), 0.0) + float(w)
    cells = np.array(sorted(weights), dtype=np.int64)
    return CellWeightMask(grid, cells, np.array([weights[c] for c in cells.tolist()]), sum(float(data[f"{key}_area"][0]) for key in keys))


def _region(study: Any, grid: Any) -> tuple[Any, np.ndarray]:
    """Return the placement region and each measure placement's flat index, in the measure's order."""
    from stochastics.geometry import valid_placements
    from stochastics.geometry.mask import CellWeightMask
    from stochastics.geometry.placements import ValidPlacementRegion

    from stochastics.study.sst_steps.measure import geometry

    data = np.load(study.geometry)

    def mask(key: str) -> Any:
        return CellWeightMask(grid, data[f"{key}_cells"], data[f"{key}_weights"], float(data[f"{key}_area"][0]))

    if "placement_rows" not in data:
        region = valid_placements(mask("region_watershed"), mask("domain"))
        return region, np.asarray(region.placement_indices, dtype=np.int64)
    _, _, rows, columns = geometry(study, grid)
    anchor = int(np.min(data["region_watershed_cells"]))
    anchor_row, anchor_column = divmod(anchor, grid.columns)
    flat = (anchor_row + rows) * grid.columns + anchor_column + columns
    return ValidPlacementRegion(grid, np.sort(flat), anchor_row, anchor_column, 1e-12), flat


def exact_curve(catalog: Any, history: Any, mask: Any, region: Any, placement_index: np.ndarray, depths: np.ndarray, q: np.ndarray,
                duration_hours: float | None, *, arrivals: Any = None, basin_depths: np.ndarray | None = None,
                kernels: Any = None) -> Any:
    """Return the exact rainfall curve of one scale from the measure's pair depths.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The catalog at the run's rate (with the seasonal law's selection weights under that law).
    history : stochastics.catalog.observation.CatalogObservationHistory
        Its observation history.
    mask : stochastics.geometry.mask.CellWeightMask
        The scale's mask.
    region : stochastics.geometry.placements.ValidPlacementRegion
        The placement region.
    placement_index : numpy.ndarray
        Each measure placement's flat index, in the measure's order.
    depths : numpy.ndarray
        The pair depths at the scale, ``(storms, placements)``, inches.
    q : numpy.ndarray
        Each storm's mass under the storm law; a pair carries its storm's mass over the placements, as the measure's does.
    duration_hours : float or None
        The critical duration of windowed storms, or None for whole blocks.
    arrivals : stochastics.transposition.arrivals model, optional
        The recipe's count law (None: Poisson).
    basin_depths : numpy.ndarray, optional
        The pair depths at the basin, ``(storms, placements)``: the reference scale of the count law's classes and the seasonal
        threshold. Default the scale's own depths.
    kernels : stochastics.transposition.kernels.ResponseKernels, optional
        The scale's prepared kernels of a catalog sharing ``catalog``'s storms (another rate or storm law); they are rebound to
        ``catalog`` (``with_catalog``) without decoding a block. Default prepared here.

    Returns
    -------
    stochastics.uncertainty.exact_curve.ExactRainfallFrequencyCurve
        The curve, in inches.
    """
    from stochastics.transposition.depth_table import TranspositionDepthTable
    from stochastics.transposition.kernels import ResponseKernels
    from stochastics.uncertainty.exact_curve import ExactRainfallFrequencyCurve

    storms, placements = depths.shape
    kernels = ResponseKernels(catalog, mask, region) if kernels is None else kernels.with_catalog(catalog)
    table = TranspositionDepthTable(kernels, duration_hours, np.repeat(np.arange(storms, dtype=np.int64), placements),
                                    np.tile(placement_index, storms), depths.ravel(), np.zeros(depths.size),
                                    np.repeat(q / placements, placements))
    return ExactRainfallFrequencyCurve(table, "in", history, arrivals=arrivals,
                                       reference_depths=None if basin_depths is None else basin_depths.ravel())


def curve_laws(study: Any, m: Any, law: str, catalog: Any, exposure: np.ndarray) -> tuple[Any, np.ndarray, float]:
    """Return a law's catalog (rate, and the seasonal weights under that law), its storm masses and its rate.

    Parameters
    ----------
    study : SstStudy
        The study.
    m : tables.Measure
        The variant's measure, holding each law's rate and the seasonal weights.
    law : str
        ``exposure`` or ``seasonal``.
    catalog : stochastics.catalog.StormCatalog
        The loaded catalog.
    exposure : numpy.ndarray
        Each storm's exposure rate.

    Returns
    -------
    tuple
        The catalog, the storm masses and the rate.
    """
    from stochastics.study.sst_steps.measure import storm_laws

    rate = float(m.rates[law])
    weights = np.asarray(m.data["weights"], dtype=np.float64) if "weights" in m.data else np.ones(exposure.size)
    q = storm_laws(exposure, weights)[law]
    bound = catalog
    if law == "seasonal":
        # The weights first: a calibrated rate is solved under the catalog's selection law.
        bound = bound.with_selection_weights(weights, f"study {study.name}: the seasonal storm weights of the measure")
    bound = bound.with_arrival_rate(rate, "calibrated")
    return bound, q, rate


def basin_curve(study: Any, measures: dict) -> Any:
    """Return the study's exact SST rainfall curve of the basin: the recipe's measure, rate, storm law and count law.

    The recipe's grid, rate and storm law are ``tables.resolve``'s; the depths are its corrected measure's (``<grid>-qc``, ``source-qc``
    for the catalog as found) at the basin scale. Where that measure's own rate is the recipe's, the curve is checked against it at every
    bin edge through the recipe's link (``check_curve``). The regional parent reads its mean annual maximum as the basin index.

    Parameters
    ----------
    study : SstStudy
        The study.
    measures : dict of str to tables.Measure
        The exact measures by variant.

    Returns
    -------
    stochastics.uncertainty.exact_curve.ExactRainfallFrequencyCurve
        The curve, in inches.

    Raises
    ------
    RuntimeError
        If the curve is not the measure's (``check_curve``).
    """
    from stochastics.catalog.blob import load_blob

    from stochastics.study.sst_steps.measure import (
        critical_steps,
        load_grid,
        scale_depths,
        variant_parts,
    )
    from stochastics.study.sst_steps.tables import resolve as resolve_recipe
    from stochastics.study.sst_study import BASIN_SCALE

    resolved = resolve_recipe(study, measures)
    law = resolved.recipe.storm_law
    stem = "source-qc" if resolved.normal_grid == "none" else f"{resolved.normal_grid}-qc"
    grid_name, qc, _ = variant_parts(stem)
    m = measures[stem]
    header, grid = load_grid(study)
    catalog = load_blob(study.catalog, mapped=True)[0]
    region, placement_index = _region(study, grid)
    hours = study.recipe.critical_duration_hours
    duration = None if critical_steps(header.storms, hours) is None else float(hours)
    depths = np.zeros((len(header.storms), placement_index.size))
    for j, depth in scale_depths(study, grid_name, qc):
        depths[j] = depth[m.index[BASIN_SCALE]]
    exposure = np.array([1.0 / s.exposure_years for s in header.storms])
    bound, q, measure_rate = curve_laws(study, m, law, catalog, exposure)
    rate = float(resolved.arrival_rate)
    if rate != measure_rate:
        bound = bound.with_arrival_rate(rate, "calibrated")
    curve = exact_curve(bound, observation_history(study, catalog), scale_mask(study, grid, BASIN_SCALE), region, placement_index, depths,
                        q, duration, arrivals=m.link.model, basin_depths=depths)
    if rate == measure_rate:
        check_curve(curve, m.link_survival(law)[m.index[BASIN_SCALE]], rate, m.link)
    return curve


def check_curve(curve: Any, survival: np.ndarray, rate: float, link: Any = None) -> float:
    """Return the largest difference of a curve's annual exceedance from the measure's at every bin edge, refusing one above ``TOLERANCE``.

    Parameters
    ----------
    curve : stochastics.uncertainty.exact_curve.ExactRainfallFrequencyCurve
        The exact curve, carrying the recipe's count law.
    survival : numpy.ndarray
        The measure's survival at the bin edges (its class split under the water-year-coupled law).
    rate : float
        The run's rate, storms a year.
    link : links.AnnualLink, optional
        The recipe's link, through which the measure's AEP is read. Default the Poisson link.

    Returns
    -------
    float
        The largest absolute AEP difference.

    Raises
    ------
    RuntimeError
        If it exceeds ``TOLERANCE``: the curve is not the measure's.
    """
    from stochastics.study.sst_steps.tables import curve_aeps, edges

    exact = curve.copy_depth_rows(edges())[:, 3]
    difference = float(np.max(np.abs(exact - curve_aeps(survival, rate, link))))
    if not difference <= TOLERANCE:
        raise RuntimeError(f"The exact rainfall curve differs from the measure by {difference:g} in AEP at a bin edge (tolerance {TOLERANCE:g}).")
    return difference


def bootstrap_limits(curve: Any, aeps: np.ndarray, replicates: int, seed: int, **laws: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return the complete-year bootstrap limits of an exact curve: the 5 and 95 % points of the replicates' quantiles.

    Parameters
    ----------
    curve : stochastics.uncertainty.exact_curve.ExactRainfallFrequencyCurve
        The exact curve, with its history.
    aeps : numpy.ndarray
        The AEPs.
    replicates : int
        The replicates.
    seed : int
        The year draws' seed.
    **laws
        ``count_law``, ``selection_weights``, ``record``, ``seasonal``: the replicates' laws (``CompleteYearRainfallBlocks``).

    Returns
    -------
    tuple of numpy.ndarray
        The lower and upper depths, inches: ``percentile_bands`` of the replicates' quantiles, read in one batch
        (``CompleteYearRainfallBootstrap.run_quantiles``, atom for atom ``resample(years).quantiles(aeps)``).
    """
    from stochastics.uncertainty.bootstrap import CompleteYearRainfallBootstrap
    from stochastics.uncertainty.uq import percentile_bands

    bootstrap = CompleteYearRainfallBootstrap(curve, RATE_POLICY, **laws)
    _, quantiles = bootstrap.run_quantiles(replicates, seed, aeps)
    tail = (1.0 - CONFIDENCE) / 2.0
    lower, _, upper, _ = percentile_bands(quantiles, lower=tail, upper=1.0 - tail)
    return lower, upper


def jackknife_limits(curve: Any, aeps: np.ndarray, **laws: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return the circular delete-5 jackknife's enforced limits of an exact curve; NaN where an ordinate is unavailable.

    Parameters
    ----------
    curve : stochastics.uncertainty.exact_curve.ExactRainfallFrequencyCurve
        The exact curve, with its history.
    aeps : numpy.ndarray
        The AEPs, strictly decreasing.
    **laws
        The deletions' laws (``CompleteYearRainfallBlocks``).

    Returns
    -------
    tuple of numpy.ndarray
        The enforced lower and upper depths, inches.
    """
    from stochastics.uncertainty.jackknife import CircularYearRainfallJackknife

    rows = CircularYearRainfallJackknife(curve, RATE_POLICY, experimental=True, **laws).run(aeps, 5, CONFIDENCE).intervals.copy_rows()
    unavailable = rows[:, 9] != 0
    lower, upper = rows[:, 7].copy(), rows[:, 8].copy()
    lower[unavailable] = upper[unavailable] = np.nan
    return lower, upper


def seasonal_identity(curve: Any, laws: dict) -> float:
    """Return how far the seasonal refit of the full record lands from the curve's own weights: the largest relative difference.

    The measure fits its weights with its own tilt (``measure.fit_weights_and_rates``) on every record storm above the threshold; the
    replicates refit with Stochastics' (``fit_seasonal_selection_weights``) on the record's storms of the study's water years. On the
    identity draw the two should agree, and ``limits.json`` records by how much they do.

    Parameters
    ----------
    curve : stochastics.uncertainty.exact_curve.ExactRainfallFrequencyCurve
        The curve of the seasonal law.
    laws : dict
        The replicates' law arguments (``selection_weights="refit"`` with its record and refit).

    Returns
    -------
    float
        ``max |s_refit / s_held - 1|`` over the storms.
    """
    from stochastics.uncertainty.bootstrap import CompleteYearRainfallBlocks

    blocks = CompleteYearRainfallBlocks(curve, RATE_POLICY, **laws)
    held = np.asarray(curve.depth_table.catalog.selection_weights, dtype=np.float64)
    refit = blocks.law.selection_weights([1] * blocks.observation_year_count)
    return float(np.max(np.abs(np.asarray(refit) / held - 1.0)))


def _laws(study: Any, law: str, link: Any, records: dict, header: Any, history: Any = None) -> dict:
    """Return the replicates' law arguments of one storm law: the policies, the record, the seasonal refit and, for a history with
    partial years, their fractional blocks."""
    from stochastics.uncertainty.laws import SeasonalRefit

    from stochastics.study.sst_steps.common import day_of_year

    settings = study.recipe.uncertainty
    arguments: dict[str, Any] = {"count_law": settings.count_law_policy}
    if history is not None and any(y.coverage == "partial" for y in history.years):
        arguments["partial_years"] = "fractional"
    needs_record = (link.model is not None) or (law == "seasonal" and settings.selection_weights_policy == "refit")
    if law == "seasonal":
        arguments["selection_weights"] = settings.selection_weights_policy
        if settings.selection_weights_policy == "refit":
            sampling = study.recipe.storm_sampling
            arguments["seasonal"] = SeasonalRefit(threshold=float(sampling.target_depth_in),
                                                  storm_days=day_of_year([s.storm_date for s in header.storms]),
                                                  harmonics=int(sampling.harmonics), period=365.0)
    if needs_record:
        if "record" not in records:
            records["record"] = record(study, link)
        arguments["record"] = records["record"]
    return arguments


def run(study: Any, measures: dict, series: dict) -> CatalogLimits | None:
    """Return the run's catalog limits and write ``limits.json``; None, with the file removed, under the two intervals.

    Parameters
    ----------
    study : SstStudy
        The study.
    measures : dict of str to tables.Measure
        The exact measures by variant.
    series : dict of str to numpy.ndarray
        Each scale's annual maxima; a scale without them has no limits.

    Returns
    -------
    CatalogLimits or None
        The limits, at ``tables.AEP_GRID`` and the record's Weibull positions, for every variant, storm law and scale.
    """
    method = study.uncertainty.method
    if method in ("storm-rate", "annual-beta", "order-statistics"):
        omit(study.tables, "limits.json")
        return None
    from stochastics.catalog.blob import load_blob
    from stochastics.catalog.observation import observation_history_metadata
    from stochastics.transposition.kernels import ResponseKernels

    from stochastics.study.sst_steps.measure import (
        critical_steps,
        load_grid,
        scale_depths,
        variant_parts,
    )
    from stochastics.study.sst_steps.tables import AEP_GRID
    from stochastics.study.sst_study import BASIN_SCALE

    header, grid = load_grid(study)
    catalog = load_blob(study.catalog, mapped=True)[0]
    history = observation_history(study, catalog)
    region, placement_index = _region(study, grid)
    duration = None if critical_steps(header.storms, study.recipe.critical_duration_hours) is None else float(study.recipe.critical_duration_hours)
    n = len(next(iter(series.values())))
    aeps = np.array(sorted(set(AEP_GRID) | set((1.0 - np.arange(1, n + 1) / (n + 1)).tolist()), reverse=True))
    exposure = np.array([1.0 / s.exposure_years for s in header.storms])
    seed = int(study.recipe.sampling.rainfall.seed)
    first = next(iter(measures.values()))
    link = first.link
    settings = study.recipe.uncertainty
    result = CatalogLimits(method, {**study.uncertainty.record, "replicates": REPLICATES if method == "bootstrap" else None,
                                    "seed": seed if method == "bootstrap" else None, "confidence": CONFIDENCE, "rate_policy": RATE_POLICY,
                                    "laws": sorted({law for m in measures.values() for law in m.laws}),
                                    "count_law": {**link.record(), "policy": settings.count_law_policy},
                                    "selection_weights": settings.selection_weights_policy, "year_pairing": "label",
                                    "history": observation_history_metadata(history), "curves": {}})
    by_grid: dict[tuple[str, bool], list[str]] = {}
    for variant in measures:
        grid_name, qc, _ = variant_parts(variant)
        by_grid.setdefault((grid_name, qc), []).append(variant)
    records: dict[str, Any] = {}
    # Each law's catalog once (a derivation hashes the catalog's blocks when it is first used), and each scale's kernels once,
    # rebound to every law's catalog without decoding a block.
    bound_laws = {(variant, law): curve_laws(study, measures[variant], law, catalog, exposure) for variant in measures
                  for law in measures[variant].laws}
    # A replicate's count-law and seasonal refits read its draw and the record, not the scale: each (variant, law) refits once
    # per replicate and every scale reads the refit back (Stochastics' refit_cache; the results are unchanged).
    refit_caches: dict[tuple[str, str], dict] = {}
    for (grid_name, qc), variants in by_grid.items():
        head = measures[variants[0]]
        scales = [name for name in head.labels if name in series]
        held = {name: np.zeros((len(header.storms), placement_index.size)) for name in {*scales, BASIN_SCALE}}
        for j, depth in scale_depths(study, grid_name, qc):
            for name in held:
                held[name][j] = depth[head.index[name]]
        for name in scales:
            mask = scale_mask(study, grid, name)
            prepared = ResponseKernels(catalog, mask, region).prepare()
            for variant in variants:
                m = measures[variant]
                for law in m.laws:
                    bound, q, rate = bound_laws[(variant, law)]
                    curve = exact_curve(bound, history, mask, region, placement_index, held[name], q, duration, arrivals=m.link.model,
                                        basin_depths=held[BASIN_SCALE], kernels=prepared)
                    difference = check_curve(curve, m.link_survival(law)[m.index[name]], rate, m.link)
                    laws = {**_laws(study, law, m.link, records, header, history),
                            "refit_cache": refit_caches.setdefault((variant, law), {})}
                    if "seasonal" in laws and name == BASIN_SCALE:
                        result.record.setdefault("seasonal_identity_difference", {})[variant] = seasonal_identity(curve, laws)
                    lower, upper = bootstrap_limits(curve, aeps, REPLICATES, seed, **laws) if method == "bootstrap" else \
                        jackknife_limits(curve, aeps, **laws)
                    result.rows[(variant, law, name)] = (aeps, lower, upper)
                    result.record["curves"][f"{variant}/{law}/{name}"] = {"fingerprint": curve.fingerprint, "aep_difference": difference}
    study.tables.mkdir(parents=True, exist_ok=True)
    (Path(study.tables) / "limits.json").write_bytes((json.dumps(result.record, indent=1, sort_keys=True, default=str) + "\n").encode("utf-8"))
    return result
