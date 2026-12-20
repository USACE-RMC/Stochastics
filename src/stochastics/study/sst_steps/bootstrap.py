"""The year-block bootstrap of the exact SST rainfall curves: pointwise 90 % limits per variant, storm law and scale.

The unit of resampling is the record year (``docs/requirements/sst-uncertainty-quantification.md`` section 4.1, the
``resample_years`` of an unpublished research implementation). A replicate draws n years with replacement: a year's storms travel
together and a year drawn twice counts twice. Because the exact survival of a pooled catalog is the sum of its storms'
pair masses, the replicate needs no second pass over the storms: one pass accumulates the masses by (year, scale, bin)
and a replicate is the product of its draw counts with that array,

    S_b(x) = sum_y c_y M_y(x) / sum_y c_y m_y,   M_y the mass of year y above x, m_y its total mass.

The same draw resamples the record's basin annual maxima (``por_ams.csv``), so a replicate's rate is the G6 rule of the
point estimate on its own survival and its own anchors, and its curve is AEP = 1 - exp(-lambda_b S_b(x)).

Phases, one run:

``tally``      the mass array, cached as ``tally_path`` in the study's work folder; gated against the stored measure, whose
               counts the array must sum to over the years. Reruns skip it.
``resample``   ``bootstrap.csv``, among the study's tables.

Year blocks: a year is a catalog year of ``por_ams.csv``'s definition, the calendar year of the 72-hour window's last
step (``storm_year_labels``). The catalog runs from February 1979 and ``por_ams.csv`` from 1980, so there are 46 blocks
and 45 annual maxima: a draw of 1979 contributes its storms and no annual maximum.
"""

from __future__ import annotations

import json
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
from pynumerics.statistics import column_percentiles

from stochastics.study.sst_steps.common import (
    NO_PROGRESS,
    Table,
    num,
    read_commented_csv,
    resolved_grid,
    stored_grid,
    weibull_anchor_depths,
)
from stochastics.study.sst_steps.measure import (
    BIN_IN,
    BINS,
    SEED,
    depth_bins,
    load_grid,
    scale_depths,
    storm_laws,
    survival_at_edges,
)
from stochastics.study.sst_study import BASIN_SCALE, SstStudy

__all__ = [
    "ATLAS14_AEPS", "BOOTSTRAP_SEED", "GATE_TOLERANCE", "LIMITS_PERCENT", "REPLICATES", "aep_grid", "bracket_exceptions", "gate_tally", "load_tally",
    "percentile_limits", "replicate_depths", "replicate_rate", "replicate_survival", "run", "storm_year_labels", "tally_path", "year_design",
]

SCRIPT = "stochastics.study.sst_steps.bootstrap"

REPLICATES = 1000
"""The replicates of a run."""

BOOTSTRAP_SEED = SEED
"""The seed of the year draws, the measure's."""

LIMITS_PERCENT = (5.0, 95.0)
"""The percentiles of the limits, a 90 % interval."""

ATLAS14_AEPS = (0.5, 0.2, 0.1, 0.04, 0.02, 0.01, 0.005, 0.002, 0.001)
"""Atlas 14's published AEPs."""


def aep_grid() -> tuple[float, ...]:
    """Return the written AEPs: the curves' grid and Atlas 14's published ones.

    Returns
    -------
    tuple of float
        The union of the two, largest first.
    """
    from stochastics.study.sst_steps.tables import AEP_GRID

    return tuple(sorted(set(AEP_GRID) | set(ATLAS14_AEPS), reverse=True))


GATE_TOLERANCE = 1e-9
"""The largest relative difference of the tally's bins from the stored measure's, over bins holding mass."""

REPORT_AEPS = (0.5, 0.1, 0.01)
ENDED_AEP = 0.001


def storm_year_labels(dates: list, hours: float) -> np.ndarray:
    """Return each storm's year: the calendar year of its window's last step, as ``por_ams.csv`` years a maximum.

    Parameters
    ----------
    dates : list of datetime.datetime
        The storms' dates, each the start of its window at 00:00.
    hours : float
        The window's length; the last step ends this long after the date.

    Returns
    -------
    numpy.ndarray
        The years, as integers.
    """
    return np.array([(date + timedelta(hours=float(hours))).year for date in dates], dtype=np.int64)


def year_design(rng: np.random.Generator, years: int, replicates: int) -> np.ndarray:
    """Return how often each replicate draws each year, ``(replicates, years)``; every row sums to ``years``.

    Parameters
    ----------
    rng : numpy.random.Generator
        The stream of the draws.
    years : int
        The year blocks; each replicate draws this many with replacement.
    replicates : int
        The replicates.

    Returns
    -------
    numpy.ndarray
        The draw counts, float64.
    """
    draws = rng.integers(0, years, size=(replicates, years))
    return np.stack([np.bincount(row, minlength=years) for row in draws]).astype(np.float64)


def replicate_survival(year_mass: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Return the strict survival at the bin edges of each design.

    Parameters
    ----------
    year_mass : numpy.ndarray
        One scale's bin masses per year, ``(years, bins + 1)``, laid out by ``measure.depth_bins``.
    design : numpy.ndarray
        The draw counts, ``(replicates, years)``.

    Returns
    -------
    numpy.ndarray
        The survivals normalized for the drawn mass, ``(replicates, bins)``; NaN for a replicate that draws no mass.

    Raises
    ------
    ValueError
        If the masses are not finite and non-negative, the draw counts are not whole and non-negative, or the
        shapes disagree.
    """
    year_mass = np.asarray(year_mass, dtype=np.float64)
    design = np.asarray(design, dtype=np.float64)
    if (year_mass.ndim != 2 or design.ndim != 2 or design.shape[1] != year_mass.shape[0]
            or not np.all(np.isfinite(year_mass) & (year_mass >= 0.))
            or not np.all(np.isfinite(design) & (design >= 0.) & (design == np.floor(design)))):
        raise ValueError("year_mass needs finite non-negative masses and design needs whole draw counts per year.")
    # A replicate that draws no mass (every drawn year empty) has no survival: its row is NaN.
    with np.errstate(divide="ignore", invalid="ignore"):
        return design @ survival_at_edges(year_mass) / (design @ year_mass.sum(axis=1))[:, None]


def replicate_rate(curve: np.ndarray, ams: np.ndarray, counts: np.ndarray, anchors: np.ndarray) -> float:
    """Return the G6 rate of one replicate: the median anchor rate on its survival and its annual maxima.

    Parameters
    ----------
    curve : numpy.ndarray
        The replicate's basin survival at the bin edges.
    ams : numpy.ndarray
        The basin annual maximum of each year, NaN for a year without one.
    counts : numpy.ndarray
        The replicate's draw count of each year.
    anchors : numpy.ndarray
        The in-set anchor return periods.

    Returns
    -------
    float
        The rate in storms per year.

    Raises
    ------
    ValueError
        If an anchor depth lies above the replicate's deepest pair.
    """
    from stochastics.study.sst_steps.tables import g6_rate

    kept = np.isfinite(ams)
    sample = np.repeat(ams[kept], counts[kept].astype(np.int64))
    full = np.zeros(BINS)
    full[:curve.size] = curve
    rate = float(np.median(g6_rate(full, weibull_anchor_depths(sample, anchors), anchors)))
    if not np.isfinite(rate):
        raise ValueError("A replicate's anchor depth lies above its deepest pair.")
    return rate


def replicate_depths(curves: np.ndarray, rates: np.ndarray, aeps: np.ndarray) -> np.ndarray:
    """Return each replicate's depth at the AEPs, ``(replicates, aeps)``; NaN where its curve ends before the AEP.

    Parameters
    ----------
    curves : numpy.ndarray
        Each replicate's survival at the bin edges, ``(replicates, bins)``.
    rates : numpy.ndarray
        Each replicate's rate, storms per year.
    aeps : numpy.ndarray
        The AEPs.

    Returns
    -------
    numpy.ndarray
        The depths, in.
    """
    from stochastics.study.sst_steps.tables import quantiles_at

    return np.array([quantiles_at(curve, rate, aeps) for curve, rate in zip(curves, rates, strict=True)])


def percentile_limits(depths: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the pointwise lower and upper limits and how many replicates ended before each AEP.

    A limit is NaN where any replicate ended before the AEP: its depth there is not resolved by the catalog, and neither
    dropping it (which conditions on the replicates that hold a deep storm) nor filling it would be a percentile of the
    B replicates.

    Parameters
    ----------
    depths : numpy.ndarray
        The replicates' depths at the AEPs, ``(replicates, aeps)``, NaN where a curve ended.

    Returns
    -------
    tuple of numpy.ndarray
        The lower and upper ``LIMITS_PERCENT`` percentiles at each AEP, and the count of replicates ended before it.
    """
    (lower, upper), ended = column_percentiles(depths, np.divide(LIMITS_PERCENT, 100.0))
    resolved = ended == 0
    return np.where(resolved, lower, np.nan), np.where(resolved, upper, np.nan), ended


def bracket_exceptions(rows: list[dict], points: dict[tuple[str, str, str, float], float]) -> list[dict]:
    """Return the rows of a limits table whose point falls outside its limits, with the point; blank limits pass.

    Parameters
    ----------
    rows : list of dict
        The rows of ``bootstrap.csv``.
    points : dict
        The point depth by (variant, law, scale, aep).

    Returns
    -------
    list of dict
        The exceptions, each row with its ``point_in``.
    """
    out = []
    for row in rows:
        point = points.get((row["variant"], row["law"], row["scale"], float(row["aep"])))
        if point is None or not row["lower_in"] or not row["upper_in"]:
            continue
        if not float(row["lower_in"]) <= point <= float(row["upper_in"]):
            out.append(row | {"point_in": point})
    return out


def tally_path(study: SstStudy, grid: str) -> Path:
    """Return the cache of a grid's mass array.

    Parameters
    ----------
    study : SstStudy
        The study, whose work folder holds the cache.
    grid : str
        The stored normal grid.

    Returns
    -------
    pathlib.Path
        ``<grid>-qc-year-tally.npz`` in the work folder.
    """
    return study.work / f"{grid}-qc-year-tally.npz"


def write_tally(study: SstStudy, grid: str, progress=NO_PROGRESS) -> None:
    """Accumulate the mass by (law, year, scale, bin), gate it against the stored measure and cache it.

    Parameters
    ----------
    study : SstStudy
        The study.
    grid : str
        The stored normal grid; its corrected measure ``<grid>-qc`` is the gate.
    progress : Progress, optional
        Counts the storms.

    Raises
    ------
    RuntimeError
        If the tally does not sum to the stored measure (``gate_tally``).
    """
    from stochastics.study.sst_steps.tables import Measure

    header, _ = load_grid(study)
    measure = Measure(study, f"{grid}-qc")
    exposure = np.array([1.0 / s.exposure_years for s in header.storms])
    laws = storm_laws(exposure, measure.data["weights"])
    labels = storm_year_labels([s.storm_date for s in header.storms], header.duration_hours)
    years, block = np.unique(labels, return_inverse=True)
    top = int(np.ceil(measure.data["storm_max"].max() / BIN_IN)) + 1
    placements = int(measure.data["placements"])
    scales = len(measure.labels)
    tally = np.zeros((len(measure.laws), years.size, scales, top + 1))
    offset = np.arange(scales)[:, None] * (top + 1)
    started = time.perf_counter()
    for j, depth in scale_depths(study, grid, qc=True):
        bins = depth_bins(depth, bins=top)
        pairs = np.bincount((bins + offset).ravel(), minlength=scales * (top + 1)).reshape(scales, top + 1)
        for a, law in enumerate(measure.laws):
            tally[a, block[j]] += laws[law][j] / placements * pairs
        progress.count(j + 1, len(header.storms))
    gate_tally(tally, measure.data["counts"])
    temporary = tally_path(study, grid).with_suffix(".tmp.npz")
    np.savez_compressed(temporary, tally=tally, years=years, labels=np.array(measure.labels), laws=np.array(measure.laws))
    temporary.replace(tally_path(study, grid))
    print(f"[tally] {tally.shape} done {time.perf_counter() - started:.0f} s", flush=True)


def gate_tally(tally: np.ndarray, counts: np.ndarray) -> float:
    """Raise unless the years sum to the stored measure's ``counts`` (law, group, scale, bin); return the worst difference.

    Parameters
    ----------
    tally : numpy.ndarray
        The mass array, ``(laws, years, scales, bins)``.
    counts : numpy.ndarray
        The stored measure's counts, ``(laws, groups, scales, bins)``.

    Returns
    -------
    float
        The largest relative difference of the years' sum from the pooled counts, over the bins holding mass.

    Raises
    ------
    RuntimeError
        If the measure holds mass above the tally's bins, the worst difference passes ``GATE_TOLERANCE``, or an empty bin of the
        measure holds mass in the tally.
    """
    tally = np.asarray(tally, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    if (tally.ndim != 4 or counts.ndim != 4 or tally.shape[::2] != counts.shape[::2]
            or tally.shape[-1] > counts.shape[-1]):
        raise RuntimeError("The tally and counts need matching laws, scales and compatible bins.")
    if not np.all(np.isfinite(tally) & (tally >= 0.)) or not np.all(np.isfinite(counts) & (counts >= 0.)):
        raise RuntimeError("The tally and counts must be finite and non-negative.")
    pooled = counts.sum(axis=1)
    top = tally.shape[-1]
    if pooled[..., top:].sum() != 0.0:
        raise RuntimeError("The stored measure holds mass above the tally's bins.")
    summed = tally.sum(axis=1)
    held = pooled[..., :top] > 0
    if not held.any() or not np.isfinite(summed).all() or not np.isfinite(pooled).all():
        raise RuntimeError("The tally comparison requires finite totals and positive pooled mass.")
    worst = float(np.max(np.abs(summed[held] / pooled[..., :top][held] - 1.0)))
    if worst > GATE_TOLERANCE or np.any(summed[~held] != 0.0):
        raise RuntimeError(f"The year tally differs from the stored measure by {worst}.")
    return worst


def load_tally(study: SstStudy, grid: str) -> dict[str, np.ndarray]:
    """Return the cached mass array with its years, scale labels and laws.

    Parameters
    ----------
    study : SstStudy
        The study.
    grid : str
        The stored normal grid.

    Returns
    -------
    dict of str to numpy.ndarray
        ``tally``, ``years``, ``labels`` and ``laws``, as ``write_tally`` saved them.
    """
    with np.load(tally_path(study, grid)) as data:
        return {key: data[key] for key in data.files}


def basin_series(study: SstStudy, years: np.ndarray) -> np.ndarray:
    """Return the record's basin annual maximum of each block year, NaN for a year ``por_ams.csv`` does not hold.

    Parameters
    ----------
    study : SstStudy
        The study.
    years : numpy.ndarray
        The block years.

    Returns
    -------
    numpy.ndarray
        The basin maxima, in.
    """
    from stochastics.study.sst_steps.tables import record

    series, record_years, _ = record(study)
    by_year = dict(zip(record_years, series[BASIN_SCALE].tolist(), strict=True))
    return np.array([by_year.get(int(y), np.nan) for y in years])


def header_lines(replicates: int, rates: dict, years: np.ndarray, ended: dict) -> list[str]:
    """Return the table's provenance lines.

    Parameters
    ----------
    replicates : int
        The replicates.
    rates : dict
        The rate limits by ``variant/law``.
    years : numpy.ndarray
        The block years.
    ended : dict
        By ``variant/law`` and scale, the replicates ended before each AEP.

    Returns
    -------
    list of str
        The header lines of ``bootstrap.csv``.
    """
    return [
        f"generator: {SCRIPT}",
        ("curve: AEP = 1 - exp(-lambda_b S_b(x)), S_b the exact survival of the (storm, placement) pairs under the replicate's years, "
         f"normalized for its drawn mass; first bin edge at or below the AEP, bin {BIN_IN} in, as curves.csv"),
        (f"bootstrap: {replicates} year-block replicates, seed {BOOTSTRAP_SEED}, the same drawn years for every variant, law and "
         f"scale; n = {years.size} draws with replacement from the blocks {int(years[0])}-{int(years[-1])}; a block is the calendar year of "
         "the 72-hour window's last step, the year of por_ams.csv"),
        ("1979: the catalog holds storms from February 1979 and por_ams.csv starts in 1980, so a draw of 1979 adds its storms and no "
         "annual maximum, and that replicate's anchors rest on fewer than 46 years"),
        ("rate: re-estimated per replicate by the G6 rule (median of the in-set anchors, Weibull anchor depths of the drawn basin "
         "maxima of por_ams.csv, survival at those depths); the -l10 variant holds its rate at 10, so only the storm resampling moves"),
        "held fixed: the seasonal storm weights and the normalization grid, neither refitted in a replicate",
        (f"limits: pointwise {LIMITS_PERCENT[0]:g} and {LIMITS_PERCENT[1]:g} % percentiles of the depth at the AEP, a 90 % interval, not "
         "coverage-qualified; it holds the catalog's sampling variability given the fixed weights and grid, no more"),
        ("blank: a limit is blank where any replicate's curve ends before the AEP (its deepest pair sits above the AEP); ended replicates are "
         "neither dropped from the percentile nor extrapolated"),
        "rates: " + json.dumps(rates, sort_keys=True),
        "ended: " + json.dumps(ended, sort_keys=True),
    ]


def resample(study: SstStudy, grid: str, replicates: int = REPLICATES) -> dict:
    """Write ``bootstrap.csv`` and return what the run reports.

    Parameters
    ----------
    study : SstStudy
        The study.
    grid : str
        The stored normal grid; the variants are its corrected measure and the same with the rate held at 10.
    replicates : int, optional
        The replicates.

    Returns
    -------
    dict
        ``rows``, the table's rows; ``points``, by (variant, law, scale, aep) the point depth, the depth at the all-years-once
        rate and the replicates ended; ``rates``, the rate limits by ``variant/law``; ``ended``, the ended replicates by scale.

    Raises
    ------
    RuntimeError
        If the tally fails its gate, or a variant's measure does not share its scales, laws and depths.
    ValueError
        If a replicate's anchor depth lies above its deepest pair.
    """
    from stochastics.study.sst_steps.tables import Measure, quantiles_at, record

    anchors = np.array(study.anchors_t, dtype=float)
    MEASURE = f"{grid}-qc"
    VARIANTS = ((MEASURE, True), (f"{MEASURE}-l10", False))
    AEPS = aep_grid()
    held = set(record(study)[0])
    cache = load_tally(study, grid)
    tally, years = cache["tally"], cache["years"]
    labels, laws = [str(s) for s in cache["labels"]], [str(s) for s in cache["laws"]]
    measures = {variant: Measure(study, variant) for variant, _ in VARIANTS}
    gate_tally(tally, measures[MEASURE].data["counts"])
    for measure in measures.values():
        if measure.labels != labels or measure.laws != laws:
            raise RuntimeError(f"{measure.variant} does not share the tally's scales and laws.")
        if float(np.abs(measure.data["counts"] - measures[MEASURE].data["counts"]).max()) != 0.0:
            raise RuntimeError(f"{measure.variant} does not hold the tally's depths.")
    ams = basin_series(study, years)
    aeps = np.array(AEPS)
    design = year_design(np.random.default_rng(BOOTSTRAP_SEED), years.size, replicates)
    once = np.ones((1, years.size))
    basin = labels.index(BASIN_SCALE)
    rows, rate_report, ended_report, points = [], {}, {}, {}
    for variant, estimated in VARIANTS:
        stored = measures[variant].rates
        for a, law in enumerate(laws):
            key = f"{variant}/{law}"
            if estimated:
                basin_curves = replicate_survival(tally[a, :, basin], design)
                rates = np.array([replicate_rate(c, ams, n, anchors) for c, n in zip(basin_curves, design, strict=True)])
                identity = replicate_rate(replicate_survival(tally[a, :, basin], once)[0], ams, once[0], anchors)
            else:
                rates, identity = np.full(replicates, stored[law]), stored[law]
            low, high = (float(v) for v in column_percentiles(np.reshape(rates, (-1, 1)), np.divide(LIMITS_PERCENT, 100.0))[0][:, 0])
            rate_report[key] = {"rate_lower": round(low, 4), "rate_upper": round(high, 4), "rate_point": round(stored[law], 4),
                                "rate_all_years_once": round(identity, 4)}
            ended_report[key] = {}
            for k, scale in enumerate(labels):
                if scale not in held:
                    continue
                curves = replicate_survival(tally[a, :, k], design)
                lower, upper, ended = percentile_limits(replicate_depths(curves, rates, aeps))
                point = quantiles_at(replicate_survival(tally[a, :, k], once)[0], stored[law], aeps)
                at_identity = quantiles_at(replicate_survival(tally[a, :, k], once)[0], identity, aeps)
                for i, aep in enumerate(AEPS):
                    rows.append({"variant": variant, "law": law, "scale": scale, "aep": num(aep),
                                 "lower_in": num(round(float(lower[i]), 3)), "upper_in": num(round(float(upper[i]), 3))})
                    points[(variant, law, scale, aep)] = (float(point[i]), float(at_identity[i]), int(ended[i]))
                if ended.any():
                    ended_report[key][scale] = {num(a_): int(n) for a_, n in zip(AEPS, ended.tolist(), strict=True) if n}
            print(f"[resample] {key}: rate {low:.3f} {high:.3f}", flush=True)
    table = Table("bootstrap.csv", ["variant", "law", "scale", "aep", "lower_in", "upper_in"],
                    header_lines(replicates, rate_report, years, ended_report))
    for row in rows:
        table.add(**row)
    table.write(study.tables)
    return {"rows": rows, "points": points, "rates": rate_report, "ended": ended_report}


def sanity(study: SstStudy, grid: str, result: dict) -> None:
    """Print the checks the report relies on: the all-years-once curve, the basin limits, the ended replicates, the bracket.

    Parameters
    ----------
    study : SstStudy
        The study, whose ``curves.csv`` is compared.
    grid : str
        The stored normal grid.
    result : dict
        What ``resample`` returned.
    """
    points, rows = result["points"], result["rows"]
    measure = f"{grid}-qc"
    published: dict[tuple[str, str, str, float], float] = {}
    for row in read_commented_csv(study.tables / "curves.csv"):
        published[(row["variant"], row["law"], row["scale"], float(row["aep"]))] = float(row["depth_in"])
    for name, position in (("the stored rate", 0), ("the all-years-once rate", 1)):
        differences = [abs(v[position] - published[key]) for key, v in points.items()
                       if key in published and np.isfinite(v[position])]
        print(f"[sanity] all years once at {name} against curves.csv: {len(differences)} depths, worst {max(differences):.4f} in, "
              f"share above one bin {np.mean(np.array(differences) > BIN_IN + 1e-9):.4f}", flush=True)
    print(f"[sanity] rates {json.dumps(result['rates'], sort_keys=True)}", flush=True)
    for row in rows:
        if row["scale"] == BASIN_SCALE and float(row["aep"]) in REPORT_AEPS:
            print(f"[sanity] {row['variant']} {row['law']} BA AEP {row['aep']}: {row['lower_in']} to {row['upper_in']} in, "
                  f"point {points[(row['variant'], row['law'], row['scale'], float(row['aep']))][0]}", flush=True)
    for variant in (measure, f"{measure}-l10"):
        for law in ("seasonal", "exposure"):
            ended = [v[2] for (name, rule, _, aep), v in points.items() if name == variant and rule == law and aep == ENDED_AEP]
            print(f"[sanity] {variant}/{law}: replicates ended before AEP {ENDED_AEP}, per scale: max {max(ended)}", flush=True)
    blank = sum(1 for row in rows if not row["lower_in"])
    print(f"[sanity] blank rows {blank} of {len(rows)}; ended {json.dumps(result['ended'], sort_keys=True)}", flush=True)
    exceptions = bracket_exceptions(rows, {key: v[0] for key, v in points.items()})
    print(f"[sanity] point outside its limits: {len(exceptions)} of {len(rows)}", flush=True)
    for row in exceptions[:40]:
        print(f"[sanity]   {row}", flush=True)


def run(study: SstStudy, progress=NO_PROGRESS, replicates: int = REPLICATES, retally: bool = False) -> None:
    """Run the tally when it is not cached, then the replicates, and print the checks; not a default step of the recipe, since the report reads none of it.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress, optional
        Counts the storms of the tally.
    replicates : int, optional
        The replicates.
    retally : bool, optional
        True rebuilds the tally even when it is cached.
    """
    grid = stored_grid(resolved_grid(study))
    started = time.perf_counter()
    if retally or not tally_path(study, grid).exists():
        write_tally(study, grid, progress)
    tallied = time.perf_counter()
    result = resample(study, grid, replicates)
    print(f"[bootstrap] tally {tallied - started:.0f} s, replicates {time.perf_counter() - tallied:.0f} s", flush=True)
    sanity(study, grid, result)
