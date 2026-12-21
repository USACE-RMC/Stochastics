"""Pass 2 of the POT recipe: both event rules, read off one placement cube, at every separation.

The cube holds every window at every placement, so a separation or a line costs seconds and nothing is built. For each separation this measures the
counted rate of the site rule and of the domain rule, the home placement against the pool, and how Poisson the events are, at the home placement and at
a spread of placements across the domain.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pynumerics.statistics import column_percentiles
from stochastics.transposition.threshold import threshold_path as _threshold_path

from stochastics.study.sst_steps.common import poisson_interval
from stochastics.study.sst_steps.day_cube import FIRST_DAY, upper_bound, window_depths
from stochastics.study.sst_steps.pot_fit import ladder, select_threshold
from stochastics.study.sst_steps.site_pot import (
    BIN_IN,
    BINS,
    depth_bins,
    arrival_ratio,
    day_water_years,
    dispersion,
    domain_event_mask,
    extremal_index,
    pooled_counts,
    rate_above,
    site_event_mask,
    year_blocks,
)

__all__ = ["LINES_IN", "SELECTION_SHARE", "SEPARATIONS", "V_LINES_IN", "SelectionLine", "annual_maximum_shares", "choose_selection_line",
           "deseasonalized", "homogeneity", "home_diagnostics", "home_events", "ladder", "load_depths", "measure", "runs_parity", "sample_sites",
           "select_threshold", "selection_line", "subbasin_masks", "subbasin_tallies", "subbasin_shares", "threshold_path", "upper_bound", "write_selection"]

SEPARATIONS = (3, 4, 5, 6, 7)
"""The separations tested, days between window starts."""

LINES_IN = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)
"""The lines the rates and tests are read at."""

SITES = 200
"""The placements the per-site tests read, spread through the placement list."""

FEWEST_EVENTS = 20
"""A site's test at a line needs this many events."""

ACF_LAGS = 30
"""The largest lag of the ACF plots, days or events."""

V_LINES_IN = (0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
"""The candidate selection lines, on the basin depth of an event."""


def load_depths(pot_dir: Path, variant: str) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Return ``D(d, x)``, the window start days, the home column and the cube ``U(d, x)`` is formed from, read into memory.

    Parameters
    ----------
    pot_dir : pathlib.Path
        The basin's POT folder, holding ``cube_<variant>.npy`` and ``placements.npz``.
    variant : str
        The cube's grid: ``source`` or a normal grid's name.

    Returns
    -------
    tuple
        ``D(d, x)``, ``(days - 2, placements)``, inches; each row's window start, ``datetime64[D]``; the home column; the cube
        ``C(d, x)``, ``(days, placements)``, inches.
    """
    cube = np.load(pot_dir / f"cube_{variant}.npy")
    home = int(np.load(pot_dir / "placements.npz")["home"])
    depths = window_depths(cube)
    days = np.datetime64(FIRST_DAY, "D") + np.arange(depths.shape[0])
    return depths, days, home, cube


def sample_sites(placements: int, home: int, count: int = SITES) -> np.ndarray:
    """Return evenly spread placements, with the home placement among them.

    Parameters
    ----------
    placements : int
        The placements of the cube.
    home : int
        The home column.
    count : int, default ``SITES``
        The placements spread through the list, before the home is added.

    Returns
    -------
    numpy.ndarray
        The sorted, distinct placement columns, int64.
    """
    return np.unique(np.r_[home, np.linspace(0, placements - 1, min(count, placements)).round().astype(np.int64)])


def _site_tests(depths: np.ndarray, mask: np.ndarray, sites: np.ndarray, days_index: np.ndarray, years: np.ndarray, separation: int, record_years: float) -> list[dict]:
    """Return, per line, the dispersion and arrival ratio over the sample of sites."""
    rows = []
    first, last = int(years.min()) + 1, int(years.max()) - 1
    span = last - first + 1
    whole = (years >= first) & (years <= last)
    for line in LINES_IN:
        dispersions, dispersion_p, ratios, ratio_p, counts = [], [], [], [], []
        for x in sites.tolist():
            kept = np.flatnonzero(mask[:, x] & (depths[:, x] >= line))
            if kept.size < FEWEST_EVENTS:
                continue
            counts.append(kept.size)
            by_year = np.bincount(years[kept][whole[kept]] - first, minlength=span)
            value, p = dispersion(by_year)
            dispersions.append(value)
            dispersion_p.append(p)
            ratio, p = arrival_ratio(days_index[kept].astype(np.float64), separation_days=separation, years=record_years)
            ratios.append(ratio)
            ratio_p.append(p)
        if counts:
            rows.append({"line_in": line, "sites": len(counts), "mean_events": float(np.mean(counts)), "dispersion": float(np.mean(dispersions)),
                         "dispersion_rejected": float(np.mean(np.array(dispersion_p) < 0.05)), "arrival_ratio": float(np.mean(ratios)),
                         "arrival_rejected": float(np.mean(np.array(ratio_p) < 0.05))})
    return rows


def measure(depths: np.ndarray, days: np.ndarray, home: int, *, separations: tuple[int, ...] = SEPARATIONS) -> dict:
    """Return both rules' counted rates, tables and tests at each separation.

    Parameters
    ----------
    depths : numpy.ndarray
        ``D(d, x)``, ``(days, placements)``.
    days : numpy.ndarray
        Each row's window start, ``datetime64[D]``.
    home : int
        The home column.
    separations : tuple of int, optional
        The separations.

    Returns
    -------
    dict
        ``years``, ``placements``, ``blocks``, and per separation in ``by_separation``: the ``site`` and ``domain`` tables, their ``rates`` at
        ``LINES_IN``, the home rates, the domain events, and the ``site_tests``.
    """
    placements = depths.shape[1]
    record_years = days.size / 365.25
    water_years = day_water_years(days)
    blocks = year_blocks(water_years)
    total = int(blocks.max()) + 1
    sites = sample_sites(placements, home)
    index = np.arange(days.size)
    out = {"years": record_years, "placements": placements, "blocks": total, "by_separation": {}}
    for separation in separations:
        site = site_event_mask(depths, separation)
        domain = domain_event_mask(depths, separation)
        site_table = pooled_counts(depths, site, blocks, total=total)
        domain_table = pooled_counts(depths, domain, blocks, total=total)
        home_depths = depths[site[:, home], home]
        domain_windows = np.flatnonzero(domain[:, 0])
        marks = depths[domain_windows].max(axis=1)
        out["by_separation"][separation] = {
            "site": site_table, "domain": domain_table,
            "site_rates": [rate_above(site_table, q, years=record_years, placements=placements) for q in LINES_IN],
            "domain_rates": [rate_above(domain_table, q, years=record_years, placements=placements) for q in LINES_IN],
            "home_counts": [int((home_depths > q).sum()) for q in LINES_IN],
            "home_events": (np.flatnonzero(site[:, home]), home_depths),
            "domain_counts": [int((marks > q).sum()) for q in LINES_IN],
            "domain_events": (domain_windows, marks),
            "site_tests": _site_tests(depths, site, sites, index, water_years, separation, record_years),
        }
    return out


def threshold_path(table: np.ndarray, candidates: tuple[float, ...]) -> list[tuple[float, float]]:
    """Return ``(candidate, p)`` of the block score test at each candidate against those above it.

    Parameters
    ----------
    table : numpy.ndarray
        Pooled counts per block and depth bin, ``(blocks, BINS + 1)``.
    candidates : tuple of float
        The candidate thresholds, inches, ascending.

    Returns
    -------
    list of tuple of float
        One ``(candidate, p)`` per candidate but the last, which has none above it.
    """
    return _threshold_path(table, candidates, bin_width=BIN_IN, bins=BINS)


def homogeneity(home_count: int, home_years: float, rate: float, conf: float = 0.90) -> tuple[float, float, float]:
    """Return ``c(q)``, the home's count rate over the pool's, with its exact interval on the home's count.

    Parameters
    ----------
    home_count : int
        The home placement's events above the line.
    home_years : float
        The years of the home's record.
    rate : float
        The pool's rate above the line, events a year at a mean placement, positive.
    conf : float, default 0.90
        The confidence of the Poisson interval.

    Returns
    -------
    tuple of float
        ``c(q)`` and the low and high ends of its interval.
    """
    low, high = poisson_interval(home_count, conf)
    mean = rate * home_years
    return home_count / mean, low / mean, high / mean


def deseasonalized(series: np.ndarray, days: np.ndarray, harmonics: int = 3) -> np.ndarray:
    """Return a daily series less its fitted seasonal cycle, since the raw ACF of a daily series is mostly the season.

    The cycle is a least-squares fit of a constant and ``harmonics`` annual sine and cosine pairs.

    Parameters
    ----------
    series : numpy.ndarray
        The daily values.
    days : numpy.ndarray
        Each value's day, ``datetime64[D]``.
    harmonics : int, default 3
        The harmonics of the seasonal cycle.

    Returns
    -------
    numpy.ndarray
        The residuals, the shape of ``series``.
    """
    angle = 2 * np.pi * (days - days[0]).astype(np.float64) / 365.25
    design = np.column_stack([np.ones(angle.size)] + [f(k * angle) for k in range(1, harmonics + 1) for f in (np.cos, np.sin)])
    return series - design @ np.linalg.lstsq(design, series, rcond=None)[0]


def home_events(depths: np.ndarray, home: int, separation: int) -> tuple[np.ndarray, float, float]:
    """Return the home placement's events and the threshold range of their diagnostics.

    Parameters
    ----------
    depths : numpy.ndarray
        ``D(d, x)``.
    home : int
        The home column.
    separation : int
        The separation, days.

    Returns
    -------
    tuple
        The events (one per storm, the site rule's), and the lowest and highest thresholds of a mean residual life or
        parameter stability plot of them: their median and their 15th largest.
    """
    series = depths[:, home].astype(np.float64)
    events = series[np.flatnonzero(site_event_mask(depths[:, [home]], separation)[:, 0])]
    if events.size < 15:
        raise ValueError(f"home placement needs at least 15 peaks for the diagnostic range, got {events.size}.")
    return events, float(column_percentiles(np.reshape(events, (-1, 1)), 0.5)[0][0]), float(np.sort(events)[-15])


def home_diagnostics(depths: np.ndarray, days: np.ndarray, home: int, separation: int, line: float, *, max_lag: int = ACF_LAGS) -> dict:
    """Return the ACF plots, the tests and the extremal index of the home placement at one separation and line.

    BestFit's mean residual life and parameter stability of the same events (``home_events``) are not computed here: this package
    does not load RMC-BestFit.

    Parameters
    ----------
    depths : numpy.ndarray
        ``D(d, x)``.
    days : numpy.ndarray
        Each row's window start.
    home : int
        The home column.
    separation : int
        The separation, days.
    line : float
        The line of the exceedance series and the tests, inches.
    max_lag : int, optional
        The largest ACF lag.

    Returns
    -------
    dict
        Each ACF and PACF as ``(lags, values)``, with the 95 % band of a white series, the ``tests`` of the peaks, the ``arrival`` test,
        and the ``extremal_index`` and its implied run in days.
    """
    from stochastics.study.sst_steps.pot_tools import autocorrelations, hypothesis_tests

    series = depths[:, home].astype(np.float64)
    peaks = np.flatnonzero(site_event_mask(depths[:, [home]], separation)[:, 0])
    above = peaks[series[peaks] > line]
    exceeds = (series > line).astype(np.float64)
    theta, run = extremal_index(np.flatnonzero(exceeds))
    years = days.size / 365.25
    return {
        "line": line, "events": int(above.size),
        "daily_raw": autocorrelations(series, max_lag), "daily": autocorrelations(deseasonalized(series, days), max_lag),
        "exceedance": autocorrelations(deseasonalized(exceeds, days), max_lag),
        "peak_depths": autocorrelations(series[above], min(max_lag, above.size // 4)),
        "gaps": autocorrelations(np.diff(above).astype(np.float64), min(max_lag, above.size // 4)),
        "band_daily": 1.96 / np.sqrt(days.size), "band_peaks": 1.96 / np.sqrt(above.size),
        "tests": hypothesis_tests(series[above]),
        "arrival": arrival_ratio(above.astype(np.float64), separation_days=separation, years=years),
        "extremal_index": theta, "implied_run_days": run,
    }


def runs_parity(depths: np.ndarray, days: np.ndarray, sites: np.ndarray, separation: int, line: float) -> dict:
    """Return how the fast site rule's events above a line compare with Numerics' runs at a sample of placements.

    Parameters
    ----------
    depths : numpy.ndarray
        ``D(d, x)``, ``(days, placements)``, inches.
    days : numpy.ndarray
        Each row's window start, ``datetime64[D]``.
    sites : numpy.ndarray
        The placement columns compared.
    separation : int
        The separation, days.
    line : float
        The line, inches.

    Returns
    -------
    dict
        ``fast``, the site rule's events; ``runs``, the runs' events; ``shared``, the runs' events the site rule also keeps; and the
        ``line``, the number of ``sites`` and the ``separation``.
    """
    from stochastics.study.sst_steps.pot_tools import peaks_over_threshold

    fast = runs = shared = 0
    for x in sites.tolist():
        series = depths[:, x].astype(np.float64)
        mask = site_event_mask(depths[:, [x]], separation)[:, 0]
        kept = np.flatnonzero(mask & (series > line))
        found, _ = peaks_over_threshold(series, days[0], line, separation - 1)
        fast, runs, shared = fast + kept.size, runs + found.size, shared + int(np.isin(found, kept).sum())
    return {"fast": fast, "runs": runs, "shared": shared, "line": line, "sites": int(sites.size), "separation": separation}


def subbasin_masks(folder: Path, grid) -> tuple[list[str], list[tuple[np.ndarray, np.ndarray]]]:
    """Return the names and the ``(cells, weights)`` of the sub-basin polygons in a folder, on the catalog grid.

    The whole-basin boundary kept beside them, ``watershed-boundary.geojson``, is left out.

    Parameters
    ----------
    folder : pathlib.Path
        The folder of ``.geojson`` polygons, one sub-basin each.
    grid : stochastics.geometry.Grid
        The catalog grid.

    Returns
    -------
    tuple
        The names, the file stems in sorted order; and each sub-basin's flat cell indices, int64, and weights, float64.
    """
    from stochastics.geometry import rasterize

    from stochastics.study.sst_steps.geometry import read_polygon

    files = sorted(f for f in Path(folder).glob("*.geojson") if f.stem != "watershed-boundary")
    masks = [rasterize(read_polygon(file), grid) for file in files]
    return [f.stem for f in files], [(np.asarray(m.cell_indices, dtype=np.int64), np.asarray(m.weights, dtype=np.float64)) for m in masks]


def subbasin_tallies(day_path: Path, subs: list, normal: np.ndarray | None, row_shift: np.ndarray, column_shift: np.ndarray, basin_depths: np.ndarray, events: np.ndarray,
                     *, lines: tuple[float, ...] = V_LINES_IN, batch: int = 32, progress=None) -> tuple[np.ndarray, np.ndarray]:
    """Return what the basin's events put on each sub-basin, by depth bin, in all and from events under each line.

    Parameters
    ----------
    day_path : pathlib.Path
        The daily totals.
    subs : list of tuple
        Each sub-basin's cells and weights.
    normal : numpy.ndarray or None
        The normal grid.
    row_shift, column_shift : numpy.ndarray
        The placements.
    basin_depths : numpy.ndarray
        ``D(d, x)`` of the basin.
    events : numpy.ndarray
        The basin's event pairs.
    lines : tuple of float, optional
        The candidate lines, on the basin depth.
    batch : int, default 32
        Windows transformed together.
    progress : Progress, optional
        Counts windows.

    Returns
    -------
    tuple of numpy.ndarray
        ``all`` pairs per sub-basin and depth bin, and ``below`` per line, sub-basin and depth bin.
    """
    from scipy import fft

    from stochastics.study.sst_steps.day_cube import COUNT_TO_IN, WINDOW_DAYS
    from stochastics.study.sst_steps.measure import depth_spectra

    totals = np.load(day_path, mmap_mode="r")
    shape = totals.shape[1:]
    _, pad, spectra = depth_spectra(subs, normal, shape)
    rows, columns = row_shift % pad[0], column_shift % pad[1]
    divide = None if normal is None else 1.0 / normal
    every = np.zeros((len(subs), BINS + 1), dtype=np.int64)
    under = np.zeros((len(lines), len(subs), BINS + 1), dtype=np.int64)
    wanted = np.flatnonzero(events.any(axis=1))
    for begin in range(0, wanted.size, batch):
        chosen = wanted[begin:begin + batch]
        fields = np.stack([np.asarray(totals[d:d + WINDOW_DAYS]).sum(axis=0, dtype=np.float64) for d in chosen.tolist()]) * COUNT_TO_IN
        if divide is not None:
            fields *= divide
        forward = fft.rfft2(fields, s=pad, workers=-1)
        for k, day in enumerate(chosen.tolist()):
            surfaces = fft.irfft2(forward[k] * spectra, s=pad, axes=(-2, -1), workers=-1)
            placed = np.flatnonzero(events[day])
            values = np.maximum(surfaces[:, rows[placed], columns[placed]], 0.0)
            bins = depth_bins(values)
            basin = basin_depths[day, placed]
            for i in range(len(subs)):
                every[i] += np.bincount(bins[i], minlength=BINS + 1)
                for j, line in enumerate(lines):
                    low = basin < line
                    if low.any():
                        under[j, i] += np.bincount(bins[i][low], minlength=BINS + 1)
        if progress is not None:
            progress.count(begin + chosen.size, wanted.size)
    return every, under


def subbasin_shares(every: np.ndarray, under: np.ndarray, *, years: float, placements: int) -> np.ndarray:
    """Return the share of each sub-basin's annual maxima that events under each line supply, ``(lines, sub-basins)``, with no sampling.

    The annual maximum of a Poisson process falls at depth ``q`` with density ``rate(q) exp(-Lambda(q))``. So a line's share is that density
    with the rate of the events under the line, over the probability that the year holds any event at all.

    Parameters
    ----------
    every : numpy.ndarray
        Pairs per sub-basin and depth bin, ``(sub-basins, BINS + 1)``, as ``subbasin_tallies`` gives them.
    under : numpy.ndarray
        Pairs from events under each line, ``(lines, sub-basins, BINS + 1)``.
    years : float
        The years of the record.
    placements : int
        The placements.

    Returns
    -------
    numpy.ndarray
        The shares, ``(lines, sub-basins)``.
    """
    rate = every[:, 1:] / (years * placements)
    above = np.cumsum(rate[:, ::-1], axis=1)[:, ::-1]
    beyond = np.exp(-(above - rate / 2))
    wet = -np.expm1(-above[:, 0])
    low = under[:, :, 1:] / (years * placements)
    return (low * beyond).sum(axis=2) / wet


def selection_line(shares: np.ndarray, epsilon: float, lines: tuple[float, ...] = V_LINES_IN) -> float:
    """Return the highest line at which the worst sub-basin's share stays at most ``epsilon``; the lowest line if none does.

    Parameters
    ----------
    shares : numpy.ndarray
        The shares, ``(lines, sub-basins)``, as ``subbasin_shares`` gives them.
    epsilon : float
        The largest share allowed.
    lines : tuple of float, default ``V_LINES_IN``
        The lines, inches, one per row of ``shares``.

    Returns
    -------
    float
        The line, inches.

    Raises
    ------
    ValueError
        If ``lines`` and the rows of ``shares`` differ in number.
    """
    worst = shares.max(axis=1)
    passing = [line for line, value in zip(lines, worst.tolist(), strict=True) if value <= epsilon]
    return max(passing) if passing else min(lines)


SELECTION_SHARE = 0.02
"""The largest share of the worst sub-basin's annual maxima that storms below the selection line may supply."""


def annual_maximum_shares(values: np.ndarray, rates: np.ndarray, marks: np.ndarray, lines: tuple[float, ...]) -> np.ndarray:
    """Return the share of each target's annual maxima that events with a mark below each line supply, exact for Poisson years of an event set.

    Each event recurs as a Poisson process at its own rate. The year's maximum at a target is the deepest event of the year, so the events
    tied at a value ``x`` are the maximum with probability ``(1 - exp(-W_x)) exp(-Lambda(> x))``, ``W_x`` their summed rate and ``Lambda(> x)``
    the rate of deeper events, shared among them in proportion to their rates. A line's share is the sum over the events below it, over the
    probability that the year holds any event, ``1 - exp(-Lambda)``. With routed peaks as the values it is the routed share; with sub-basin
    depths, the rainfall share.

    Parameters
    ----------
    values : numpy.ndarray
        Each target's value of every event, ``(targets, events)``: a routed peak flow or a sub-basin depth.
    rates : numpy.ndarray
        Each event's rate, events a year (for ``N`` events drawn uniformly from a catalog at rate ``lambda``, ``lambda / N`` each).
    marks : numpy.ndarray
        Each event's mark, inches: its storm's ``r(X)``, the deepest basin depth over the domain's placements.
    lines : tuple of float
        The candidate selection lines, inches.

    Returns
    -------
    numpy.ndarray
        The shares, ``(lines, targets)``.

    Raises
    ------
    ValueError
        If the events' rates, marks and values disagree in number, or a rate is negative.
    """
    values = np.atleast_2d(np.asarray(values, dtype=np.float64))
    rates, marks = np.asarray(rates, dtype=np.float64), np.asarray(marks, dtype=np.float64)
    if not values.shape[1] == rates.size == marks.size:
        raise ValueError("Every event needs one rate, one mark and one value at each target.")
    if np.any(rates < 0):
        raise ValueError("An event's rate must not be negative.")
    below = (np.asarray(lines, dtype=np.float64)[:, None] > marks[None, :]).astype(np.float64)
    total = float(rates.sum())
    wet = -math.expm1(-total)
    out = np.zeros((len(lines), values.shape[0]))
    for t, row in enumerate(values):
        levels, group = np.unique(row, return_inverse=True)
        weight = np.bincount(group, weights=rates, minlength=levels.size)
        deeper = total - np.cumsum(weight)
        maximum = -np.expm1(-weight) * np.exp(-deeper)
        share = np.divide(maximum, weight, out=np.zeros_like(weight), where=weight > 0)[group] * rates
        out[:, t] = below @ share / wet
    return out


@dataclass(frozen=True)
class SelectionLine:
    """The selection line v of a catalog and the shares it was chosen on.

    Parameters
    ----------
    v_in : float
        The highest line at which the worst target's share is at most ``epsilon``, inches; NaN when no line is.
    basis : str
        ``routed`` when the shares are of routed flows, ``rainfall`` when of sub-basin depths.
    epsilon : float
        The largest share allowed.
    lines : tuple of float
        The candidate lines, inches.
    medians, worsts : tuple of float
        The median and the largest share over the targets at each line.
    worst_names : tuple of str
        The target with the largest share at each line, empty without names.
    """

    v_in: float
    basis: str
    epsilon: float
    lines: tuple[float, ...]
    medians: tuple[float, ...]
    worsts: tuple[float, ...]
    worst_names: tuple[str, ...]

    def _at_v(self, values: tuple):
        """Return the entry of ``values`` at the chosen line, or None without one."""
        return None if math.isnan(self.v_in) else values[self.lines.index(self.v_in)]

    @property
    def median(self) -> float:
        """The median share over the targets at v; NaN without a line."""
        value = self._at_v(self.medians)
        return math.nan if value is None else value

    @property
    def worst(self) -> float:
        """The largest share over the targets at v; NaN without a line."""
        value = self._at_v(self.worsts)
        return math.nan if value is None else value

    @property
    def worst_name(self) -> str:
        """The target with the largest share at v; empty without a line or names."""
        value = self._at_v(self.worst_names)
        return "" if value is None else value


def choose_selection_line(shares: np.ndarray, lines: tuple[float, ...], *, basis: str, epsilon: float = SELECTION_SHARE, names=None) -> SelectionLine:
    """Return the selection line v: the highest line such that storms with a mark below it supply at most ``epsilon`` of the worst target's annual maxima.

    The shares are routed where routed flows exist (``annual_maximum_shares`` of routed peaks), rainfall shares
    otherwise (``subbasin_shares``, or ``annual_maximum_shares`` of sub-basin depths); the line carries its basis. Rainfall shares
    understate routed ones, so a rainfall line is no lower than the routed line would be.

    Parameters
    ----------
    shares : numpy.ndarray
        The shares, ``(lines, targets)``.
    lines : tuple of float
        The lines, inches, one per row of ``shares``.
    basis : str
        ``routed`` or ``rainfall``.
    epsilon : float, default ``SELECTION_SHARE``
        The largest share allowed.
    names : sequence of str, optional
        The targets' names.

    Returns
    -------
    SelectionLine
        The line, NaN when no line keeps the worst target at or under ``epsilon``, and the shares at every line.

    Raises
    ------
    ValueError
        If ``basis`` is neither, or ``lines`` and the rows of ``shares`` differ in number.
    """
    if basis not in ("routed", "rainfall"):
        raise ValueError(f"The basis of a selection line is routed or rainfall, not {basis!r}.")
    shares = np.asarray(shares, dtype=np.float64)
    if shares.shape[0] != len(lines):
        raise ValueError("Every line needs one row of shares.")
    worst = shares.max(axis=1)
    passing = [line for line, value in zip(lines, worst.tolist(), strict=True) if value <= epsilon]
    at = shares.argmax(axis=1)
    return SelectionLine(float(max(passing)) if passing else math.nan, basis, float(epsilon), tuple(float(x) for x in lines),
                         tuple(float(np.median(r)) for r in shares), tuple(float(x) for x in worst),
                         tuple(str(names[i]) if names is not None else "" for i in at.tolist()))


def write_selection(path: Path, line: SelectionLine) -> Path:
    """Write a selection line as ``selection.csv``: per candidate line its basis, median and worst share, worst target, and whether it is v.

    Parameters
    ----------
    path : pathlib.Path
        The file.
    line : SelectionLine
        The line.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["line_in", "basis", "epsilon", "median_share", "worst_share", "worst_name", "chosen"])
        for k, value in enumerate(line.lines):
            writer.writerow([repr(value), line.basis, repr(line.epsilon), repr(line.medians[k]), repr(line.worsts[k]), line.worst_names[k],
                             int(value == line.v_in)])
    return path
