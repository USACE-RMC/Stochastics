"""Pass 3 scoring: every way of keeping storms, read against the hourly classic-POT curve and the basin's own record, as report tables.

``hour_pass`` leaves the complete hourly sample of one basin. This step reads it and writes the tables of the POT Storm Catalog Report under
``study.pot_dir / "hourly" / "report"``; the report reads them and computes nothing. Candidates:

``pot72``, ``pot96``   classic POT at every placement, 3 days and 4 days between event starts; ``pot72`` is the reference curve.
``pot_daily``          classic POT at 3 days on midnight starts only, from the daily cube: what the daily screen gives.
``list``, ``topK``     today's domain list on hourly starts: the deepest window of the whole domain, a 96-hour block, all storms or the deepest K a year.
``groups``, ``groupsK`` storm groups: today's 4-day list by day, each kept as a 143-hour block in which every placement reads its own deepest 72 hours.
``old``                the existing top-30 catalog, midnight starts, read on the daily cube.

Each candidate is read at three rates: ``count`` (storms a year), ``multiplier`` (count times the reference's rate over the candidate's at the
reference's 2-year depth, a count on the complete record) and ``calibrated`` (the calibrator's rate, ``-ln(1 - 1/T) / S(Q_T)`` strict at the
basin's committed anchors, median over the anchors, through ``stochastics.transposition.enumeration``). The observed record is the basin's own hourly 72-hour annual maxima, calendar years 1980 to 2024,
with a 90 % band from resampling whole years.

Tables: ``run.json``, ``curves.csv``, ``compare.csv``, ``observed.csv``, ``ams.csv``, ``subbasins.csv``, ``storage.csv``, ``threshold.csv``, ``sites.csv``,
and the completeness tables: ``gpa_ladder.csv``, each candidate's GPA ladder at its counted rate on the
study's grid (``pot_ladder``), and ``selection.csv``, the selection line v on rainfall shares, each storm group marked by its deepest basin
depth over the domain and every sub-basin read at the sampled placements (``pot_series.choose_selection_line``; routed shares need routed
flows, which this step does not have).
"""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from pynumerics.statistics import column_percentiles

from stochastics.study.sst_steps.common import NO_PROGRESS, weibull_anchor_depths
from stochastics.study.sst_steps.day_cube import COUNT_TO_IN, FIRST_DAY, window_depths
from stochastics.study.sst_steps.hour_pass import SEPARATIONS_H, START_DAYS, WINDOW_H, HourlyRecord, hour_spectra
from stochastics.study.sst_steps.pot_stamps import holding_lock
from stochastics.study.sst_steps.site_pot import BIN_IN, BINS, arrival_ratio, depth_bins, day_water_years, dispersion, pooled_counts, site_event_mask, year_blocks
from stochastics.study.sst_study import SstStudy

__all__ = ["AEPS", "COMPARE_T", "KS", "OBSERVED_T", "SITE_COLUMNS", "THRESHOLD_COLUMNS", "calibrated_rate", "depth_at", "observed_record", "rate_at",
           "record_sweep", "rows_curve", "score", "tail", "threshold_tables"]

KS = (10, 20, 30)
"""Storms a year of the top-k catalogs."""

COMPARE_T = (1.25, 2, 5, 10, 25, 50, 100)
"""Return periods of the comparisons."""

OBSERVED_T = (2, 5, 10, 25)
"""Return periods read against the observed record."""

AEPS = (0.8, 0.5, 0.3, 0.2, 0.1, 0.05, 0.04, 0.02, 0.01, 0.005, 0.002, 0.001)
"""AEPs of the drawn curves."""

THRESHOLDS = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0)
"""Candidate thresholds of the shape test and the GPD ladder, inches."""

SITE_LINES = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
"""Lines of the Poisson tests at the sampled placements, inches."""

FEWEST_EVENTS = 20
"""Events a sampled placement needs above a line to be tested."""

BAND_DRAWS = 4000
STORAGE_SAMPLE = 40
GROUP_HOURS = 143
"""Hours of a storm group: starts from the day before the kept day to the end of the day after, and each start's 72 hours."""

SEED = 20261102

REPORT_FILES = ("run.json", "curves.csv", "compare.csv", "observed.csv", "ams.csv", "subbasins.csv", "storage.csv", "threshold.csv", "sites.csv",
                "gpa_ladder.csv", "selection.csv")
"""The report's tables."""


def tail(counts: np.ndarray) -> np.ndarray:
    """Return the pairs strictly above each edge ``i * BIN_IN`` of a binned count.

    Parameters
    ----------
    counts : numpy.ndarray
        Pairs per depth bin, ``(BINS + 1,)``, binned by ``depth_bins``.

    Returns
    -------
    numpy.ndarray
        The pairs above each edge, float64, the length of ``counts``: entry ``i`` sums the bins above ``i``, the last entry zero.
    """
    return np.r_[np.cumsum(counts[::-1])[::-1][1:], 0].astype(np.float64)


def depth_at(curve: np.ndarray, rate: float) -> float:
    """Return the depth at which a curve of rates by edge falls to ``rate``, log-linear between edges; 0 where it never reaches it.

    Parameters
    ----------
    curve : numpy.ndarray
        Rates above each edge ``i * BIN_IN``, events a year, not increasing.
    rate : float
        The rate sought, events a year, positive.

    Returns
    -------
    float
        The depth, inches: the last edge at or above ``rate`` when the next edge's rate is zero or there is no next edge.
    """
    above = curve >= rate
    if not above.any():
        return 0.0
    i = int(np.flatnonzero(above)[-1])
    if i + 1 >= curve.size or curve[i + 1] <= 0:
        return i * BIN_IN
    a, b = np.log(curve[i]), np.log(curve[i + 1])
    return (i + (a - np.log(rate)) / (a - b)) * BIN_IN


def rate_at(curve: np.ndarray, depth: float) -> float:
    """Return a curve's rate at a depth, log-linear between edges; the last edge's rate at or beyond it.

    Parameters
    ----------
    curve : numpy.ndarray
        Rates above each edge ``i * BIN_IN``, events a year.
    depth : float
        The depth, inches, not negative.

    Returns
    -------
    float
        The rate, events a year; the lower edge's rate where either edge's rate is zero.
    """
    i = int(np.floor(depth / BIN_IN))
    if i + 1 >= curve.size:
        return float(curve[-1])
    a, b = curve[i], curve[i + 1]
    if a <= 0 or b <= 0:
        return float(a)
    f = depth / BIN_IN - i
    return float(np.exp((1 - f) * np.log(a) + f * np.log(b)))


def rows_curve(rows, years: float) -> np.ndarray:
    """Return the yearly rate above each edge of storms placed uniformly: ``(1 / Y) sum_j share of placements above``.

    Each storm counts once a year, spread evenly over its placements.

    Parameters
    ----------
    rows : sequence of array_like
        One row per storm: its depth at every placement, inches; every row the same length.
    years : float
        The years of the record, ``Y``.

    Returns
    -------
    numpy.ndarray
        The rate above each edge ``i * BIN_IN``, events a year, ``(BINS + 1,)``; all zeros when there is no row.
    """
    counts = np.zeros(BINS + 1, dtype=np.int64)
    placements = None
    for begin in range(0, len(rows), 256):
        block = np.asarray(rows[begin:begin + 256], dtype=np.float64)
        placements = block.shape[1]
        counts += np.bincount(depth_bins(block).ravel(), minlength=BINS + 1)
    return tail(counts) / (years * placements) if placements else tail(counts)


def calibrated_rate(rows, anchors: dict[float, float]) -> tuple[float, dict[float, float]]:
    """Return the calibrator's rate of storms placed uniformly: the median over the anchors of ``-ln(1 - 1/T) / S(Q_T)``, strict.

    ``S(Q_T)`` is the share of storm-placement pairs strictly above the anchor depth, each storm weighted equally over its placements.

    Parameters
    ----------
    rows : sequence of array_like
        One row per storm: its depth at every placement, inches.
    anchors : dict of float to float
        The anchor depth ``Q_T``, inches, by return period ``T``, years.

    Returns
    -------
    tuple
        The median rate, storms a year, and the rate at each anchor by return period.
    """
    from stochastics.transposition import enumeration

    arrays = [np.asarray(r, dtype=np.float64) for r in rows]
    z, w = enumeration.pooled_exceedance(arrays, enumeration.pair_weights(np.array([a.size for a in arrays])))
    ts = np.array(sorted(anchors))
    s = enumeration.step_exceedance(z, w, np.array([anchors[t] for t in ts]), convention="strict")
    lam = -np.log1p(-1.0 / ts) / s
    return float(np.median(lam)), dict(zip(ts.tolist(), lam.tolist()))


def observed_record(home: np.ndarray, *, draws: int = BAND_DRAWS, seed: int = SEED) -> dict:
    """Return the basin's hourly 72-hour annual maxima, calendar 1980 to 2024, their Weibull depths and a 90 % whole-year band.

    Parameters
    ----------
    home : numpy.ndarray
        The basin's 72-hour depth at its own place for each hourly start from ``FIRST_DAY`` T00, inches.
    draws : int, default ``BAND_DRAWS``
        The resamples of whole years.
    seed : int, default ``SEED``
        The seed of the resampling.

    Returns
    -------
    dict
        ``years`` and ``ams``, the calendar years and their maxima, inches; ``point``, ``low`` and ``high``, the Weibull depth at each
        return period of ``OBSERVED_T`` and the 5th and 95th percentiles of the resampled depths, inches.
    """
    stamps = np.datetime64(f"{FIRST_DAY}T00", "h") + np.arange(home.size)
    calendar = stamps.astype("datetime64[Y]").astype(int) + 1970
    years = np.arange(1980, 2025)
    ams = np.array([home[calendar == y].max() for y in years])
    point = weibull_anchor_depths(ams, OBSERVED_T)
    rng = np.random.default_rng(seed)
    resampled = np.array([weibull_anchor_depths(ams[rng.integers(0, ams.size, ams.size)], OBSERVED_T) for _ in range(draws)])
    low, high = column_percentiles(resampled, [0.05, 0.95])[0]
    return {"years": years, "ams": ams, "point": dict(zip(OBSERVED_T, point)), "low": dict(zip(OBSERVED_T, low)), "high": dict(zip(OBSERVED_T, high))}


def _committed_anchors(study: SstStudy, variant: str) -> dict[float, float]:
    path = study.tables / "lambda_anchors.csv"
    out = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(line for line in handle if not line.startswith("#")):
            if row["variant"] == variant and row["law"] == "exposure" and row["in_set"] == "True":
                out[float(row["anchor_t_years"])] = float(row["anchor_depth_in"])
    return out


def _domain_list(r: np.ndarray, separation_h: int) -> np.ndarray:
    from stochastics.gridded.decluster import decluster_peaks

    wet = np.flatnonzero(r > 0)
    kept = wet[decluster_peaks(wet.astype(np.int64), r[wet], min_separation_h=separation_h)]
    return kept[np.argsort(-r[kept], kind="stable")]


def _group_days(day_max: np.ndarray) -> np.ndarray:
    from stochastics.gridded.decluster import decluster_peaks

    r_day = np.asarray(day_max.max(axis=1))
    wet = np.flatnonzero(r_day > 0)
    kept = wet[decluster_peaks(wet.astype(np.int64) * 24, r_day[wet], min_separation_h=96)]
    kept = kept[np.argsort(-r_day[kept], kind="stable")]
    return kept[(kept >= 1) & (kept + 1 < day_max.shape[0])]


def _write(path: Path, header: list[str], rows: list) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def record_sweep(record: HourlyRecord, days: int, depth_starts: np.ndarray, count_starts: np.ndarray, on_depths, on_counts, *, batch: int = 256,
                 progress=NO_PROGRESS) -> None:
    """Read the record once, day by day, and hand over the 72-hour totals of chosen starts.

    ``on_depths(starts, totals)`` takes float64 inch totals ``(n, cells)`` of starts in ``depth_starts``: the running sum the sub-basin pass
    always kept, hour by hour in the same order (``kernels.record_sweep``). ``on_counts(starts, totals)`` takes exact int64 count totals of
    starts in ``count_starts``, what ``window_rows`` summed, ``batch`` starts at a time. A start's total is complete at its 72nd hour.

    Parameters
    ----------
    record : HourlyRecord
        The record.
    days : int
        Days to read from the first.
    depth_starts, count_starts : numpy.ndarray
        Sorted start hours.
    on_depths, on_counts : callable
        Take the totals.
    batch : int, default 256
        Count totals handed over together.
    progress : Progress
        Counts days.
    """
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    from stochastics.study.sst_steps.kernels import record_sweep as sweep

    cells = record.shape[0] * record.shape[1]
    ring, total, counts_total = np.zeros((cells, WINDOW_H), dtype=np.uint16), np.zeros(cells), np.zeros(cells, dtype=np.int64)
    depth_ends, count_ends = np.asarray(depth_starts, dtype=np.int64) + WINDOW_H - 1, np.asarray(count_starts, dtype=np.int64) + WINDOW_H - 1
    for ends in (depth_ends, count_ends):
        if np.any(np.diff(ends) <= 0):
            raise ValueError("The starts of a sweep must be distinct and in order.")
    held_starts, held = [], []
    with ThreadPoolExecutor(3) as decoder:
        ahead = deque(decoder.submit(record.day, day) for day in range(min(8, days)))
        try:
            for day in range(days):
                counts = ahead.popleft().result()
                if day + 8 < days:
                    ahead.append(decoder.submit(record.day, day + 8))
                first = day * 24
                d0, d1 = np.searchsorted(depth_ends, [first, first + 24])
                c0, c1 = np.searchsorted(count_ends, [first, first + 24])
                depth_out = np.empty((d1 - d0, cells))
                count_out = np.empty((c1 - c0, cells), dtype=np.int64)
                sweep(counts.reshape(24, cells), first, COUNT_TO_IN, ring, total, counts_total, depth_ends[d0:d1], depth_out, count_ends[c0:c1], count_out)
                if d1 > d0:
                    on_depths(depth_ends[d0:d1] - (WINDOW_H - 1), depth_out)
                if c1 > c0:
                    held_starts.append(count_ends[c0:c1] - (WINDOW_H - 1))
                    held.append(count_out)
                    if sum(part.shape[0] for part in held) >= batch:
                        on_counts(np.concatenate(held_starts), np.concatenate(held))
                        held_starts, held = [], []
                progress.count(day + 1, days)
        finally:
            for waiting in ahead:
                waiting.cancel()
    if held:
        on_counts(np.concatenate(held_starts), np.concatenate(held))


THRESHOLD_COLUMNS = ("u_in", "p", "rate", "xi", "xi_lo", "xi_hi", "scale_star", "scale_star_lo", "scale_star_hi")
"""The columns of ``threshold.csv``: each candidate line's score-test p, pooled rate, and GPD shape and modified scale with their bands."""

SITE_COLUMNS = ("line_in", "sites", "dispersion", "share_rejecting", "arrival_ratio", "arrival_share_rejecting")
"""The columns of ``sites.csv``: at each line, the sampled placements tested, their mean count dispersion and arrival ratio, and the shares
rejecting Poisson counts and Poisson arrivals at 5 %."""


def threshold_tables(stream, *, years: float, placements: int, fit_workers: int = 1) -> tuple[list[list], list[list]]:
    """Return the threshold table and the Poisson table of a grid's hourly stream: the rows of ``threshold.csv`` and ``sites.csv``.

    The threshold table is the classic diagnostic of the pooled 72-hour site events by water-year block: at each line of ``THRESHOLDS``
    the blocked score test against the lines above it (``pot_series.threshold_path``) and the GPD ladder's rate, shape and modified scale
    with their whole-block bands (``pot_fit.ladder``). The Poisson table tests each sampled placement's events above each line of
    ``SITE_LINES``: the dispersion of its counts by whole water year and its arrival ratio against a seasonal Poisson process with the
    same dead time, a site counting when it holds at least ``FEWEST_EVENTS`` events.

    Parameters
    ----------
    stream : mapping
        The grid's ``stream_<grid>.npz`` of ``hour_pass``: ``hist_72``, ``sampled``, ``event_site_72``, ``event_start_72`` and
        ``event_depth_72``.
    years : float
        The record's years.
    placements : int
        The placements of the pool.
    fit_workers : int, default 1
        Processes that fit the ladder.

    Returns
    -------
    tuple of list
        The rows of ``THRESHOLD_COLUMNS`` and of ``SITE_COLUMNS``.
    """
    from stochastics.study.sst_steps.pot_fit import ladder
    from stochastics.study.sst_steps.pot_series import threshold_path

    table = stream["hist_72"]
    threshold_rows = [[u, p, row["rate"], row["xi"], row["xi_lo"], row["xi_hi"], row["scale_star"], row["scale_star_lo"], row["scale_star_hi"]]
                      for (u, p), row in zip(threshold_path(table, THRESHOLDS), ladder(table, THRESHOLDS[:-1], years=years, placements=placements,
                                                                                        workers=fit_workers))]
    sites = int(np.asarray(stream["sampled"]).size)
    by_site = np.argsort(stream["event_site_72"], kind="stable")
    cuts = np.searchsorted(stream["event_site_72"][by_site], np.arange(sites + 1))
    event_start, event_depth = stream["event_start_72"][by_site], stream["event_depth_72"][by_site]
    # Establish exposure from the start calendar, including complete years without sampled events.
    first = np.datetime64(FIRST_DAY, "D")
    stop = first + np.timedelta64(int(round(years * 365.25)), "D")
    event_years = day_water_years(first + (event_start // 24).astype("timedelta64[D]"))
    first_year = int(day_water_years(first))
    if first > np.datetime64(f"{first_year - 1}-10-01"):
        first_year += 1
    last_year = int(day_water_years(stop)) - 1
    whole = (event_years >= first_year) & (event_years <= last_year)
    site_rows = []
    for line in SITE_LINES:
        values, rejects, ratios, late = [], 0, [], 0
        for site in range(sites):
            at = slice(cuts[site], cuts[site + 1])
            mine = event_depth[at] > line
            if mine.sum() < FEWEST_EVENTS or last_year <= first_year or not np.any(mine & whole[at]):
                continue
            counts = np.bincount(event_years[at][mine & whole[at]] - first_year, minlength=last_year - first_year + 1)
            value, p = dispersion(counts)
            ratio, p_arrival = arrival_ratio(event_start[at][mine] / 24.0, separation_days=3, years=years)
            values.append(value)
            rejects += p < 0.05
            ratios.append(ratio)
            late += p_arrival < 0.05
        if values:
            site_rows.append([line, len(values), float(np.mean(values)), rejects / len(values), float(np.mean(ratios)), late / len(values)])
    return threshold_rows, site_rows


@holding_lock
def score(study: SstStudy, progress=NO_PROGRESS, *, ks: tuple[int, ...] = KS, subbasin_folder: Path | None = None,
          workers: int = 8, fit_workers: int = 1) -> Path:
    """Write the report tables of one basin's hourly sample and return their folder.

    The record is read once (``record_sweep``) for the sub-basin depths and the listed storms' rows of every grid, and the GPD ladder is
    fitted in ``fit_workers`` processes. The tables are those of a read per storm. When the report's stamp is current (``pot_stamps``),
    nothing is read or written.

    Parameters
    ----------
    study : SstStudy
        The study, after ``hour_pass.run``.
    progress : Progress
        Counts the days of the record read.
    ks : tuple of int
        Storms a year of the top-k catalogs.
    subbasin_folder : pathlib.Path, optional
        GeoJSON sub-basins, when the study's geometry holds the whole basin only.
    workers : int, default 8
        Threads that transform the listed storms.
    fit_workers : int, default 1
        Processes that fit the GPD ladder, about 10 s of fits on one. Processes are spawned on Windows, which runs the calling script's
        top level again in each, so pass more than 1 only from a script whose work sits under ``if __name__ == "__main__":``.

    Returns
    -------
    pathlib.Path
        The folder of the report tables, ``study.pot_dir / "hourly" / "report"``.

    Raises
    ------
    IndexError
        If a sub-basin cell leaves the grid at a sampled placement.
    """
    from concurrent.futures import ThreadPoolExecutor

    from stochastics.catalog.blob import read_blob_header

    from stochastics.study.sst_steps import pot_stamps
    from stochastics.study.sst_steps.common import resolved_grid, stored_grid
    from stochastics.study.sst_steps.hour_pass import hour_depths
    from stochastics.study.sst_steps.measure import geometry, load_grid, load_normal
    from stochastics.study.sst_steps.pot_ladder import gpa_ladder, write_ladder
    from stochastics.study.sst_steps.pot_series import V_LINES_IN, annual_maximum_shares, choose_selection_line, subbasin_masks, write_selection

    begin = time.perf_counter()
    hourly = study.pot_dir / "hourly"
    out = hourly / "report"
    out.mkdir(parents=True, exist_ok=True)
    years = START_DAYS / 365.25
    grid_name = stored_grid(resolved_grid(study))
    variants = list(dict.fromkeys((grid_name, "source")))
    _, grid = load_grid(study)
    shape = (grid.rows, grid.columns)
    names, subs, row_shift, column_shift = geometry(study, grid)
    if len(names) <= 1 and subbasin_folder is not None:
        names, subs = subbasin_masks(subbasin_folder, grid)
    with np.load(study.geometry) as data:
        cells, weights = data["watershed_cells"].astype(np.int64), data["watershed_weights"].astype(float)
    placements = int(row_shift.size)
    header = read_blob_header(study.catalog) if study.catalog is not None and Path(study.catalog).exists() else None
    from stochastics.study.sst_steps.archive_pass import record_digest

    inputs = {"product": "report", "record": record_digest(study)[0], "normals": [pot_stamps.arrays_digest(load_normal(study, v, shape)) for v in variants],
              "hourly": {name: pot_stamps.stamped(study, name) for name in (f"hourly_{'_'.join(variants)}", *(f"stream_{v}" for v in variants))},
              "gates": {path.name: pot_stamps.file_digest(path) for path in sorted(hourly.glob("hourly*.json"))},
              "cubes": {v: pot_stamps.stamped(study, f"cube_{v}") if (study.pot_dir / f"cube_{v}.npy").exists() else None for v in variants},
              "anchors": pot_stamps.file_digest(study.tables / "lambda_anchors.csv"), "basin": study.pot_dir.name, "ks": list(ks),
              "catalog": None if header is None else [[str(s.storm_date) for s in header.storms], Path(study.catalog).stat().st_size],
              "subbasins": [list(names), [pot_stamps.arrays_digest(c, w) for c, w in subs]], "mask": pot_stamps.arrays_digest(cells, weights),
              "placements": pot_stamps.arrays_digest(row_shift, column_shift)}
    report_digest = pot_stamps.digest(inputs)
    if pot_stamps.current(study, "report", report_digest, [out / name for name in REPORT_FILES]):
        return out
    record = HourlyRecord(hourly)
    old_days = []
    if header is not None:
        first = np.datetime64(FIRST_DAY, "D")
        old_days = [int((np.datetime64(s.storm_date, "D") - first).astype(int)) for s in header.storms]
    run = {"basin": study.pot_dir.name, "grid": grid_name, "variants": variants, "placements": placements, "years": years, "start_days": START_DAYS,
           "window_hours": WINDOW_H, "separation_hours": SEPARATIONS_H[0], "list_block_hours": 96, "group_hours": GROUP_HOURS,
           "subbasins": len(names), "record_bytes": int(record.manifest["bytes"]), "record_days": record.days, "ks": list(ks),
           "old_storms": len(old_days), "old_bytes": int(Path(study.catalog).stat().st_size) if header is not None else None, "built": datetime.now().isoformat(timespec="seconds")}
    for path in sorted(hourly.glob("hourly*.json")):
        gates = json.loads(path.read_text("utf-8"))
        for v in gates.get("variants", []):
            run.setdefault("gates", {})[v] = {"t00_gap_in": gates[v]["t00_gap_in"], "t00_checked": gates[v]["t00_gate_checked"]}
        for key in ("record_days_differing_from_day_counts", "missing_cell_hours", "corrected_cell_hours", "flagged_cell_hours"):
            if gates.get(key) is not None:
                run[key] = gates[key]
    # What the one read of the record serves: each grid's listed storms, and the (start, sampled placement) pairs of every candidate.
    streams = {variant: np.load(hourly / f"stream_{variant}.npz") for variant in variants}
    transforms = {}
    for variant in variants:
        pad, spectra, divisors = hour_spectra(cells, weights, [load_normal(study, variant, shape)], shape)
        transforms[variant] = (pad, spectra[0], divisors[0], row_shift % pad[0], column_shift % pad[1])
    kept_of = {variant: _domain_list(streams[variant]["r"], 96) for variant in variants}
    stream = streams[grid_name]
    sampled = stream["sampled"]
    day_max = np.load(hourly / f"day_max_{grid_name}.npy", mmap_mode="r")
    day_hour = np.load(hourly / f"day_hour_{grid_name}.npy", mmap_mode="r")
    group_days = _group_days(day_max)
    group_starts = np.empty((group_days.size, sampled.size), dtype=np.int64)
    for i, d in enumerate(group_days):
        block = np.asarray(day_max[d - 1:d + 2][:, sampled])
        which = block.argmax(axis=0)
        group_starts[i] = (d - 1 + which) * 24 + np.asarray(day_hour[d - 1:d + 2][:, sampled])[which, np.arange(sampled.size)]
    pairs = {"pot72": (stream["event_start_72"].astype(np.int64), stream["event_site_72"].astype(np.int64))}
    for label, n in [("groups", group_days.size)] + [(f"groups{k}", int(round(k * years))) for k in ks]:
        pairs[label] = (group_starts[:n].ravel(), np.tile(np.arange(sampled.size), n))
    for label, n in [(f"top{k}", int(round(k * years))) for k in ks]:
        pairs[label] = (np.repeat(kept_of[grid_name][:n], sampled.size), np.tile(np.arange(sampled.size), n))
    if old_days:
        days = np.array([d for d in old_days if d < START_DAYS])
        pairs["old"] = (np.repeat(days * 24, sampled.size), np.tile(np.arange(sampled.size), days.size))
    labels = list(pairs)
    keys = [pairs[label][0] * sampled.size + pairs[label][1] for label in labels]
    unique, inverse = np.unique(np.concatenate(keys), return_inverse=True)
    inverse = dict(zip(labels, np.split(inverse, np.cumsum([k.size for k in keys])[:-1])))
    starts, sites = unique // sampled.size, unique % sampled.size
    union = np.unique(np.concatenate([c for c, _ in subs]))
    matrix = np.zeros((union.size, len(subs)))
    for k, (c, w) in enumerate(subs):
        matrix[np.searchsorted(union, c), k] = w / w.sum()
    urows, ucols = union // shape[1], union % shape[1]
    shift_r, shift_c = row_shift[sampled], column_shift[sampled]
    normal = load_normal(study, grid_name, shape)
    ratio = None if normal is None else normal.flat[union][None, :]
    bounds = np.searchsorted(starts, np.arange(START_DAYS * 24 + 1))
    measured = np.zeros((unique.size, len(subs)), dtype=np.float32)
    rows_of = {variant: np.zeros((kept.size, placements), dtype=np.float32) for variant, kept in kept_of.items()}
    listed = np.unique(np.concatenate(list(kept_of.values())))
    depth_starts = np.flatnonzero(bounds[1:] > bounds[:-1])

    from stochastics.study.sst_steps.kernels import gather_cells

    flat_ratio = np.zeros(0) if ratio is None else np.ascontiguousarray(ratio[0])
    flat_normal = np.zeros(0) if normal is None else np.ascontiguousarray(normal, dtype=np.float64).reshape(-1)
    used = np.unique(sites)
    if used.size and (urows.min() + shift_r[used].min() < -shape[0] or urows.max() + shift_r[used].max() >= shape[0]
                      or ucols.min() + shift_c[used].min() < -shape[1] or ucols.max() + shift_c[used].max() >= shape[1]):
        raise IndexError("A sub-basin cell leaves the grid at a sampled placement.")

    def on_depths(found: np.ndarray, totals: np.ndarray) -> None:
        for s, flat in zip(found.tolist(), totals):
            at = slice(bounds[s], bounds[s + 1])
            values = np.empty((bounds[s + 1] - bounds[s], union.size))
            gather_cells(flat, shape[0], shape[1], urows, ucols, shift_r[sites[at]], shift_c[sites[at]], flat_ratio, flat_normal, values)
            measured[at] = np.maximum(values @ matrix, 0.0)

    with ThreadPoolExecutor(workers) as pool:
        def on_counts(found: np.ndarray, totals: np.ndarray) -> None:
            fields = totals.reshape(-1, *shape)
            for variant, kept in kept_of.items():
                order = np.argsort(kept, kind="stable")
                where = np.searchsorted(kept[order], found)
                inside = (where < kept.size) & (kept[order][np.minimum(where, kept.size - 1)] == found)
                if inside.any():
                    rows_of[variant][order[where[inside]]] = hour_depths(fields[inside], *transforms[variant], pool=pool)

        record_sweep(record, (START_DAYS * 24 + 71) // 24 + 1, depth_starts, listed, on_depths, on_counts, progress=progress)
    curve_rows, compare_rows, threshold_rows, site_rows, storage_rows = [], [], [], [], []
    factors, observed = {}, None
    for variant in variants:
        stream = streams[variant]
        anchors = _committed_anchors(study, variant)
        run.setdefault("anchors", {})[variant] = {str(k): v for k, v in anchors.items()}
        if observed is None:
            observed = observed_record(stream["home"])
        reference = tail(stream["hist_72"].sum(axis=0)) / (years * placements)
        q2 = depth_at(reference, -np.log1p(-0.5))
        curves = {("pot72", "count"): (reference, None, 1.0), ("pot96", "count"): (tail(stream["hist_96"].sum(axis=0)) / (years * placements), None, 1.0)}
        pot_factors = {t: -np.log1p(-1.0 / t) / rate_at(reference, q) for t, q in anchors.items()}
        pot_factor = float(np.median(list(pot_factors.values())))
        curves[("pot72", "calibrated")] = (reference * pot_factor, None, pot_factor)
        cube_path = study.pot_dir / f"cube_{variant}.npy"
        if cube_path.exists():
            cube = np.load(cube_path)
            depths = window_depths(cube)
            del cube
            day_years = day_water_years(np.datetime64(FIRST_DAY, "D") + np.arange(depths.shape[0]))
            daily = pooled_counts(depths, site_event_mask(depths, 3), year_blocks(day_years)).sum(axis=0)
            curves[("pot_daily", "count")] = (tail(daily) / (years * placements), None, 1.0)
            if old_days:
                old_rows = [depths[d] for d in old_days if d < depths.shape[0]]
                old = rows_curve(old_rows, years)
                lam, _ = calibrated_rate(old_rows, anchors)
                curves[("old", "count")] = (old, len(old_rows), 1.0)
                curves[("old", "calibrated")] = (old * lam / (len(old_rows) / years), len(old_rows), lam / (len(old_rows) / years))
            del depths
        kept = kept_of[variant]
        rows_all = rows_of[variant]
        curves[("list", "count")] = (rows_curve(rows_all, years), kept.size, 1.0)
        for k in ks:
            n = int(round(k * years))
            top = rows_all[:n]
            count = rows_curve(top, years)
            below = rate_at(count, q2)
            multiplier = rate_at(reference, q2) / below if below > 0 else float("nan")
            lam, _ = calibrated_rate(top, anchors)
            curves[(f"top{k}", "count")] = (count, n, 1.0)
            curves[(f"top{k}", "multiplier")] = (count * multiplier, n, multiplier)
            curves[(f"top{k}", "calibrated")] = (count * lam / (n / years), n, lam / (n / years))
        if variant == grid_name:
            best = [np.asarray(day_max[d - 1:d + 2]).max(axis=0) for d in group_days]
            group_marks = np.array([float(b.max()) for b in best])
            curves[("groups", "count")] = (rows_curve(best, years), group_days.size, 1.0)
            for k in ks:
                n = int(round(k * years))
                count = rows_curve(best[:n], years)
                lam, _ = calibrated_rate(best[:n], anchors)
                curves[(f"groups{k}", "count")] = (count, n, 1.0)
                curves[(f"groups{k}", "calibrated")] = (count * lam / (n / years), n, lam / (n / years))
            run["sampled"] = int(sampled.size)
            run["home_events_72"] = int((stream["event_site_72"] == 0).sum())
            threshold_rows, site_rows = threshold_tables(stream, years=years, placements=placements, fit_workers=fit_workers)
        factors[variant] = pot_factor
        if variant == grid_name:
            ladders = {candidate: gpa_ladder(curve, bin_in=BIN_IN) for (candidate, rule), (curve, _, _) in curves.items() if rule == "count"}
        for (candidate, rule), (curve, storms, factor) in curves.items():
            for aep in AEPS:
                curve_rows.append([candidate, variant, rule, aep, depth_at(curve, -np.log1p(-aep))])
            ref_cal = reference * pot_factor
            for t in COMPARE_T:
                rate = -np.log1p(-1.0 / t)
                depth, ref = depth_at(curve, rate), depth_at(reference, rate)
                obs = observed["point"].get(t)
                inside = "" if obs is None else int(observed["low"][t] <= depth <= observed["high"][t])
                compare_rows.append([candidate, variant, rule, storms or "", factor, t, depth, 100 * (depth / ref - 1), 100 * (depth / depth_at(ref_cal, rate) - 1),
                                     "" if obs is None else 100 * (depth / obs - 1), inside])
    run["pot_factor"] = factors
    _write(out / "curves.csv", ["candidate", "variant", "rate", "aep", "depth_in"], curve_rows)
    _write(out / "compare.csv", ["candidate", "variant", "rate", "storms", "factor", "t_years", "depth_in", "pct_vs_pot", "pct_vs_pot_calibrated", "pct_vs_observed", "inside_observed_band"], compare_rows)
    _write(out / "observed.csv", ["t_years", "depth_in", "low_in", "high_in"], [[t, observed["point"][t], observed["low"][t], observed["high"][t]] for t in OBSERVED_T])
    order = np.argsort(-observed["ams"])
    _write(out / "ams.csv", ["year", "depth_in", "aep"], [[int(observed["years"][i]), float(observed["ams"][i]), (rank + 1) / (observed["ams"].size + 1)] for rank, i in enumerate(order)])
    _write(out / "threshold.csv", list(THRESHOLD_COLUMNS), threshold_rows)
    _write(out / "sites.csv", list(SITE_COLUMNS), site_rows)
    # Sub-basins: every distinct (start, sampled placement) pair was measured once in the sweep and is credited to each candidate holding it.
    norm = years * sampled.size
    sub_curves = {}
    for label in labels:
        bins = depth_bins(measured[inverse[label]])
        sub_curves[label] = [tail(np.bincount(bins[:, k], minlength=BINS + 1)) / norm for k in range(len(subs))]
    sub_rows = []
    for label in labels:
        if label == "pot72":
            continue
        options = [("count", 1.0)]
        multiplier = [r for r in compare_rows if r[0] == label and r[1] == grid_name and r[2] == "multiplier"]
        calibrated = [r for r in compare_rows if r[0] == label and r[1] == grid_name and r[2] == "calibrated"]
        if multiplier:
            options.append(("multiplier", multiplier[0][4]))
        if calibrated:
            options.append(("calibrated", calibrated[0][4]))
        for rule, factor in options:
            for k, name in enumerate(names):
                for t in COMPARE_T:
                    rate = -np.log1p(-1.0 / t)
                    ref = depth_at(sub_curves["pot72"][k], rate)
                    depth = depth_at(sub_curves[label][k] * factor, rate)
                    ref_cal = depth_at(sub_curves["pot72"][k] * factors[grid_name], rate)
                    sub_rows.append([label, rule, factor, name, t, depth, 100 * (depth / ref - 1) if ref else "", 100 * (depth / ref_cal - 1) if ref_cal else ""])
    _write(out / "subbasins.csv", ["candidate", "rate", "factor", "subbasin", "t_years", "depth_in", "pct_vs_pot", "pct_vs_pot_calibrated"], sub_rows)
    write_ladder(out / "gpa_ladder.csv", ladders)
    # The selection line on every storm group: each sampled pair a Poisson event at 1 / (years x sampled placements) a year, marked by its group.
    group_values = measured[inverse["groups"]].T
    shares = annual_maximum_shares(group_values, np.full(group_values.shape[1], 1.0 / norm), np.repeat(group_marks, sampled.size), V_LINES_IN)
    write_selection(out / "selection.csv", choose_selection_line(shares, V_LINES_IN, basis="rainfall", names=list(names)))
    # Storage: today's float32 rectangle against lossless uint16 counts in zstd, on sampled storms of each kind.
    import zstandard

    codec = zstandard.ZstdCompressor(level=3)
    rng = np.random.default_rng(SEED)
    stream = np.load(hourly / f"stream_{grid_name}.npz")
    kept = _domain_list(stream["r"], 96)
    day_max = np.load(hourly / f"day_max_{grid_name}.npy", mmap_mode="r")
    group_days = _group_days(day_max)
    sizes = {}
    for kind, hours_, starts_ in (("72-hour storm", 72, kept[:int(round(30 * years))]), ("143-hour storm group", GROUP_HOURS, (group_days[:int(round(30 * years))] - 1) * 24)):
        picks = rng.choice(starts_, min(STORAGE_SAMPLE, starts_.size), replace=False)
        sizes[kind] = float(np.mean([len(codec.compress(np.ascontiguousarray(record.hours(int(s), hours_)).tobytes())) for s in picks]))
        rectangle = hours_ * shape[0] * shape[1] * 4
        for label, storms in [(f"top{k}" if kind.startswith("72") else f"groups{k}", int(round(k * years))) for k in ks] + [("list" if kind.startswith("72") else "groups", kept.size if kind.startswith("72") else group_days.size)]:
            storage_rows.append([label, kind, storms, rectangle / 1e6, sizes[kind] / 1e6, storms * rectangle / 1e9, storms * sizes[kind] / 1e9])
    if run["old_bytes"]:
        storage_rows.append(["old", "72-hour storm, today's file", run["old_storms"], run["old_bytes"] / run["old_storms"] / 1e6, sizes["72-hour storm"] / 1e6, run["old_bytes"] / 1e9,
                             run["old_storms"] * sizes["72-hour storm"] / 1e9])
    storage_rows.append(["record", "whole hourly record", record.days, record.days * 24 * shape[0] * shape[1] * 4 / record.days / 1e6, run["record_bytes"] / record.days / 1e6,
                         record.days * 24 * shape[0] * shape[1] * 4 / 1e9, run["record_bytes"] / 1e9])
    _write(out / "storage.csv", ["candidate", "kind", "storms", "mb_float32", "mb_compressed", "gb_float32", "gb_compressed"], storage_rows)
    run["subbasin_names"] = list(names)
    run["seconds"] = round(time.perf_counter() - begin, 1)
    (out / "run.json").write_text(json.dumps(run, indent=1, sort_keys=True, default=float) + "\n", "utf-8", newline="\n")
    pot_stamps.stamp(study, "report", report_digest, inputs)
    return out
