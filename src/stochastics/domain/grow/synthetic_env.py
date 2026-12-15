"""A wholly synthetic environment for GROW's verification: planted geometry, a storm record and arms run many times.

On a real basin a line's result mixes the method with that basin's one record, one barrier and one climate. This module
builds the rule's inputs from parts that are all known, so each claim of the method can be graded against a planted truth
on many independent records.

- **Geometry** (``geometry``): a grid of ``cell_km`` cells and a square basin of ``basin_km``. The record's data are the
  placements within ``strip_km`` of an ellipse with semi-axes ``alike_km`` (east) and ``alike_km * aspect`` (north),
  centred ``alike_offset_km`` from the basin. The ellipse is the **soft barrier**: a footprint's share outside it is its
  soft spill. A north-south divide ``wall_km`` east of the basin's centre is the **hard barrier**: a footprint's share east
  of it is the layout's spill.
- **A storm record** (``storm_field``): ``years`` water years of storms, each with a centre drawn uniformly over the
  region, a Gaussian footprint of length ``storm_km`` (log-normal spread ``storm_spread``), a log-normal magnitude, a month
  from a seasonal cycle and a site noise. A wet year has more storms everywhere (``year_sd``). Each lattice site keeps its
  ``rate * years`` largest storm depths, so its threshold, its yearly counts and the co-occurrence of its storms with its
  neighbours' come from the field. The width readings are the field's own log depth ratios at four lags.
- **Depths** (``world``): every kept depth takes its probability under the storm field's own law, one less the expected
  yearly count of storms above it (``exceedance_rate``, in closed form) over the rate kept, and that probability is mapped
  to one generalized Pareto law ``(u, a u, k)``. The map is the same in every record, so a record is a genuine random
  sample of one Poisson process of generalized Pareto exceedances: its sites share the wet and dry years, the large
  storms and the dependence between neighbours that the storm field gives them, and a homogeneous world differs from
  site to site, and from record to record, by chance alone. ``planted_growth`` is that law's annual-maximum growth curve,
  the truth the regional parent is scored against.
- **Planted differences** (``Scenario``): the sites farthest from the basin (a share of those within the wall, optionally
  in one sector) are given another growth curve at the same mean annual maximum (``lcv``), storms moved to the least
  common month (``season``), another storm width (``width``) or another level (``level``), each in steps of the method's
  own tolerance.

The driver (``run``) draws one independent storm record per replicate and runs every arm on it, so arms are paired by
record; rows stream to ``rows.jsonl`` with resume. ``score`` reads them into the verification lines: containment, walls,
homogeneous worlds kept, a growth-curve step left out, a step in a storm characteristic never joined, lattice agreement,
subsample stability, the regional parent's bias and coverage, and the cost of the heterogeneity a domain holds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from stochastics.geometry import CellWeightMask, Grid
from stochastics.random import generator
from stochastics.domain.grow import build as build_mod
from stochastics.domain.grow import homogeneity
from stochastics.domain.grow import layout as layout_mod
from stochastics.domain.grow.exceedances import Sites, gpa_reduced, pot_growth

__all__ = ["ATTRIBUTES", "LAG_LADDER", "PRESETS", "TAU", "Environment", "Field", "Scenario", "binomial_interval", "exceedance_rate", "geometry",
           "main", "planted_growth", "planted_ratio", "profile", "replicate", "run", "score", "stepped_scale", "storm_field", "suite", "world"]

LAG_LADDER = (1.0, 2.0, 4.0, 8.0)
"""The width lags read, in basin extents."""

ATTRIBUTES = ("none", "lcv", "season", "width", "level")
"""What a scenario can plant."""

TAU = 0.05
"""One step of a planted growth-curve difference: this share of the 1 % annual growth factor."""


@dataclass(frozen=True)
class Environment:
    """A synthetic basin, its barriers and its storm climate.

    Parameters
    ----------
    name : str
        A label.
    cell_km : float, default 8.0
        The grid's cell.
    lattice_km : float, default 16.0
        The fine lattice: a whole number of cells.
    coarse_km : float, default 32.0
        A coarser lattice, a subset of the fine lattice's sites.
    basin_km : float, default 176.0
        The square basin's side; a whole number of cells.
    alike_km : float, default 280.0
        The soft barrier ellipse's east semi-axis.
    aspect : float, default 1.0
        Its north semi-axis over its east one.
    alike_offset_km : tuple of float, default (0.0, 0.0)
        The ellipse centre's offset east and north of the basin's centre.
    strip_km : float, default 320.0
        The width of the data strip round the ellipse: a placement is valid where its whole footprint lies within it.
    wall_km : float or None, default None
        The hard barrier: a north-south divide this far east of the basin's centre. None plants none.
    years : int, default 45
        Water years.
    rate : float, default 10.0
        Events a year each site keeps.
    storm_km : float, default 150.0
        The median length of a storm's Gaussian footprint.
    storm_spread : float, default 0.4
        The standard deviation of the log footprint length.
    storms_per_site : float, default 40.0
        Storms a year whose footprint reaches a tenth of their peak at a point (median length).
    magnitude_sd : float, default 0.6
        The standard deviation of a storm's log peak.
    noise_sd : float, default 0.25
        The standard deviation of a site's log depth about the storm's footprint.
    year_sd : float, default 0.15
        The standard deviation of a year's log storm frequency.
    lnr_sd : float, default 0.5
        The standard deviation of a width neighbour's log depth about the footprint, beyond the site noise.
    season : float, default 0.6
        The amplitude of the monthly storm frequency (1 + season cos), peaking in ``season_peak``.
    season_peak : int, default 4
        The water month of most storms (0 = October).
    a, k, u : float
        The generalized Pareto law every site's depths follow: scale over the threshold, shape, threshold.
    """

    name: str = "synthetic"
    cell_km: float = 8.0
    lattice_km: float = 16.0
    coarse_km: float = 32.0
    basin_km: float = 176.0
    alike_km: float = 280.0
    aspect: float = 1.0
    alike_offset_km: tuple = (0.0, 0.0)
    strip_km: float = 320.0
    wall_km: float | None = None
    years: int = 45
    rate: float = 10.0
    storm_km: float = 150.0
    storm_spread: float = 0.4
    storms_per_site: float = 40.0
    magnitude_sd: float = 0.6
    noise_sd: float = 0.25
    year_sd: float = 0.15
    lnr_sd: float = 0.5
    season: float = 0.6
    season_peak: int = 4
    a: float = 0.5
    k: float = 0.0
    u: float = 1.0

    def cells(self, km: float) -> int:
        """Return a length as a whole number of cells, refusing one that is not.

        Parameters
        ----------
        km : float
            The length.

        Returns
        -------
        int
            The cells.

        Raises
        ------
        ValueError
            If the length is not a whole number of cells.
        """
        ratio = float(km) / self.cell_km
        if abs(ratio - round(ratio)) > 1e-9 or round(ratio) < 1:
            raise ValueError(f"{km:g} km is not a whole number of {self.cell_km:g} km cells.")
        return int(round(ratio))


PRESETS = {
    "kanawha-like": Environment(name="kanawha-like", basin_km=176.0, alike_km=450.0, aspect=0.55, strip_km=330.0, wall_km=360.0, a=0.47,
                                k=0.03, storm_km=130.0, storm_spread=0.5, storms_per_site=25.0, noise_sd=0.08, year_sd=0.12, lnr_sd=0.7,
                                season=1.0),
    "upper-trinity-like": Environment(name="upper-trinity-like", basin_km=128.0, alike_km=270.0, aspect=0.38, alike_offset_km=(80.0, 0.0),
                                      strip_km=440.0, wall_km=-160.0, a=0.76, k=-0.075, storm_km=100.0, storm_spread=0.5,
                                      storms_per_site=25.0, noise_sd=0.08, year_sd=0.15, lnr_sd=0.7, season=1.0),
}
"""Environments sized like two pilot layouts: site counts, storm widths against the basin, the correlation of annual
maxima with distance and the growth curve. ``kanawha-like`` has a divide two basin widths east of the basin;
``upper-trinity-like`` has one a basin width and a quarter to its west (a negative ``wall_km``), so the two walls stand on
opposite sides. Their numbers are set through ``profile``, not taken from any record."""


def geometry(env: Environment) -> tuple[layout_mod.Layout, float, np.ndarray]:
    """Return the environment's layout, the basin's area and every placement's soft spill.

    Parameters
    ----------
    env : Environment
        The environment.

    Returns
    -------
    tuple
        ``(layout, basin_area_km2, soft_spill)``: the layout's own spill is each footprint's share beyond the hard wall
        (zero without one); ``soft_spill`` is its share outside the ellipse.
    """
    basin = env.cells(env.basin_km)
    half_e = float(env.alike_km) + abs(float(env.alike_offset_km[0])) + float(env.strip_km)
    half_n = float(env.alike_km) * float(env.aspect) + abs(float(env.alike_offset_km[1])) + float(env.strip_km)
    reach_e, reach_n = int(math.ceil(half_e / env.cell_km)), int(math.ceil(half_n / env.cell_km))
    rows, columns = 2 * reach_n + basin, 2 * reach_e + basin
    cell_m = env.cell_km * 1000.0
    grid = Grid(0.0, 0.0, cell_m, cell_m, rows, columns, "EPSG:5070")
    cells = [grid.flat_index(reach_n + r, reach_e + c) for r in range(basin) for c in range(basin)]
    mask = CellWeightMask(grid, cells, np.ones(len(cells)), float(len(cells)) * grid.cell_area)
    # Each cell's fraction outside is read on a 4 x 4 subcell raster.
    sub = 4
    offsets = (np.arange(sub) + 0.5) / sub
    east = (np.arange(columns)[:, None] + offsets[None, :]).ravel() * env.cell_km - (reach_e + basin / 2.0) * env.cell_km
    north = (np.arange(rows)[:, None] + offsets[None, :]).ravel() * env.cell_km - (reach_n + basin / 2.0) * env.cell_km
    de, dn = east[None, :] - float(env.alike_offset_km[0]), north[:, None] - float(env.alike_offset_km[1])
    semi_e, semi_n = float(env.alike_km), float(env.alike_km) * float(env.aspect)
    inside = (np.hypot(de / semi_e, dn / semi_n) <= 1.0).astype(float)
    outside_soft = 1.0 - inside.reshape(rows, sub, columns, sub).mean(axis=(1, 3))
    if env.wall_km is None:
        outside_hard = np.zeros((rows, columns))
    else:
        beyond = (east > float(env.wall_km)) if env.wall_km > 0 else (east < float(env.wall_km))
        outside_hard = np.broadcast_to(beyond.astype(float)[None, :], (rows * sub, columns * sub)).reshape(rows, sub, columns, sub).mean(axis=(1, 3))
    ce = (np.arange(columns) + 0.5) * env.cell_km - (reach_e + basin / 2.0) * env.cell_km - float(env.alike_offset_km[0])
    cn = (np.arange(rows) + 0.5) * env.cell_km - (reach_n + basin / 2.0) * env.cell_km - float(env.alike_offset_km[1])
    valid = np.hypot(ce[None, :] / (semi_e + env.strip_km), cn[:, None] / (semi_n + env.strip_km)) <= 1.0
    lay = layout_mod.layout(mask, outside_hard, valid)
    soft = layout_mod.respill(lay, outside_soft).spill
    return lay, float(env.basin_km) ** 2, soft


@dataclass
class Field:
    """One storm record on the fine lattice, before its depths are mapped to a law.

    Parameters
    ----------
    placement : numpy.ndarray
        The sites' layout indices.
    east, north : numpy.ndarray
        The sites' footprint centres from the basin's, km.
    probability : numpy.ndarray
        ``(sites, years, M)`` each kept depth's non-exceedance probability under the field's law (``exceedance_rate``), NaN
        padded. A kept depth below the level the rate kept stands at has a probability below zero.
    month : numpy.ndarray
        ``(sites, years, M)`` water months, -1 padded.
    lnr : numpy.ndarray
        ``(sites, lags, years, M)`` log depth ratios.
    lags_km : numpy.ndarray
        The lags.
    """

    placement: np.ndarray
    east: np.ndarray
    north: np.ndarray
    probability: np.ndarray
    month: np.ndarray
    lnr: np.ndarray
    lags_km: np.ndarray


def exceedance_rate(env: Environment, log_depth) -> np.ndarray:
    r"""Return the storms a year whose log depth at a point exceeds a level, in expectation over the storm field.

    A storm's log depth at a point is its log peak plus the site noise, normal with standard deviation
    :math:`s = \sqrt{\texttt{magnitude\_sd}^2 + \texttt{noise\_sd}^2}`, less :math:`d^2 / (2 L^2)` at the distance
    :math:`d` from its centre. Storm centres are a Poisson process in the plane, so the count above a level :math:`x` is
    Poisson, and integrating the footprint over the plane gives its yearly mean

    .. math:: \Lambda(x) = \frac{\texttt{storms\_per\_site}}{\ln 10}\, s\, \bigl[\varphi(c) - c\,(1 - \Phi(c))\bigr],
              \qquad c = x / s,

    whatever the law of the footprint lengths. A wet or dry year multiplies it by a factor of mean 1.

    Parameters
    ----------
    env : Environment
        The climate.
    log_depth : array_like
        Levels of the log depth.

    Returns
    -------
    numpy.ndarray
        The yearly rates, NaN where the level is.

    Examples
    --------
    >>> env = Environment(storms_per_site=40.0, magnitude_sd=0.6, noise_sd=0.25)
    >>> round(float(exceedance_rate(env, 0.0)), 3)
    4.505
    """
    from pynumerics.distributions import standard_cdf

    s = math.hypot(env.magnitude_sd, env.noise_sd)
    c = np.asarray(log_depth, dtype=np.float64) / s
    finite = np.isfinite(c)
    safe = np.where(finite, c, 0.0)
    density = np.exp(-0.5 * safe * safe) / math.sqrt(2.0 * math.pi)
    above = np.asarray(standard_cdf(-safe), dtype=np.float64)
    return np.where(finite, env.storms_per_site / math.log(10.0) * s * (density - safe * above), np.nan)


def planted_growth(env: Environment, aeps, *, a: float | None = None) -> np.ndarray:
    r"""Return the annual-maximum growth factors of the law every unstepped site of a world follows.

    Storms above a depth arrive as a Poisson process whose yearly rate is ``rate`` times the generalized Pareto survival
    of that depth, times the year's factor :math:`g`, log-normal with mean 1 and log standard deviation ``year_sd``. The
    annual maximum's distribution is therefore :math:`\mathrm{E}_g\,\exp(-g\,\texttt{rate}\,S(x))`, with :math:`S` the
    survival of GPA(u, a u, k); its mean has a closed form and its quantiles are found by bisection. With ``year_sd`` zero
    this is ``exceedances.pot_growth``.

    Parameters
    ----------
    env : Environment
        The climate and the law.
    aeps : array_like
        Annual exceedance probabilities, strictly between 0 and 1.
    a : float, optional
        Another scale over the threshold, such as a stepped site's; default the environment's.

    Returns
    -------
    numpy.ndarray
        The growth factors: each quantile over the mean annual maximum.

    Examples
    --------
    >>> env = Environment(year_sd=0.0)
    >>> bool(np.allclose(planted_growth(env, [0.1, 0.01]), pot_growth(env.a, env.k, env.rate, np.array([0.1, 0.01]))))
    True
    """
    from pynumerics.special import gamma_function

    scale = float(env.a if a is None else a)
    k, rate, sd = float(env.k), float(env.rate), float(env.year_sd)
    nodes, weights = np.polynomial.hermite_e.hermegauss(48)
    year = np.exp(sd * nodes - 0.5 * sd * sd)
    weights = weights / weights.sum()

    def reduced(survival: float) -> float:
        return -math.log(survival) if abs(k) < 1e-9 else (1.0 - survival ** k) / k

    if abs(k) < 1e-9:
        mean = 0.5772156649015329 + math.log(rate) - 0.5 * sd * sd
    else:
        mean = (1.0 - float(gamma_function(1.0 + k)) * rate ** -k * math.exp(0.5 * k * (1.0 + k) * sd * sd)) / k
    out = []
    for aep in np.asarray(aeps, dtype=np.float64).ravel():
        low, high = math.log(1e-12), math.log(10.0)                # the log survival: the annual maximum's level
        for _ in range(200):
            middle = 0.5 * (low + high)
            if float((weights * np.exp(-year * rate * math.exp(middle))).sum()) > 1.0 - aep:
                low = middle
            else:
                high = middle
        out.append((1.0 + scale * reduced(math.exp(0.5 * (low + high)))) / (1.0 + scale * mean))
    return np.array(out).reshape(np.shape(aeps))


def storm_field(env: Environment, lay: layout_mod.Layout, seed: int, *, cap: int = 48) -> Field:
    """Return one storm record on the environment's fine lattice.

    Parameters
    ----------
    env : Environment
        The climate and the lattice.
    lay : layout.Layout
        The layout (``geometry``).
    seed : int
        The record's seed; stream ``synthetic-env/storms``.
    cap : int, default 48
        The most events a site may keep in one year.

    Returns
    -------
    Field
        Every fine-lattice site's kept storms: their probabilities, months and width readings.

    Raises
    ------
    ValueError
        If a site keeps ``cap`` events in one year.
    """
    rng = generator(int(seed), "synthetic-env/storms")
    on = layout_mod.lattice(lay, layout_mod.lattice_step(env.lattice_km, env.cell_km))
    east = (lay.column_shift[on] - lay.column_shift[lay.home]) * env.cell_km
    north = (lay.row_shift[on] - lay.row_shift[lay.home]) * env.cell_km
    n, years = on.size, int(env.years)
    keep_total = int(round(env.rate * years))
    margin = 3.0 * env.storm_km
    lo_e, hi_e, lo_n, hi_n = east.min() - margin, east.max() + margin, north.min() - margin, north.max() + margin
    area = (hi_e - lo_e) * (hi_n - lo_n)
    mean_l2 = env.storm_km ** 2 * math.exp(2.0 * env.storm_spread ** 2)
    density = env.storms_per_site / (math.pi * 2.0 * math.log(10.0) * mean_l2)
    months = np.arange(12)
    month_p = 1.0 + env.season * np.cos(2.0 * np.pi * (months - env.season_peak) / 12.0)
    month_p = month_p / month_p.sum()
    top = np.full((n, years, cap), -np.inf, dtype=np.float32)
    which = np.full((n, years, cap), -1, dtype=np.int64)
    storms = []  # per year: (east, north, length, log peak, month)
    offset = 0
    for y in range(years):
        g = math.exp(env.year_sd * rng.standard_normal() - 0.5 * env.year_sd ** 2)
        count = int(rng.poisson(density * area * g))
        ce, cn = rng.uniform(lo_e, hi_e, count), rng.uniform(lo_n, hi_n, count)
        length = env.storm_km * np.exp(env.storm_spread * rng.standard_normal(count))
        peak = env.magnitude_sd * rng.standard_normal(count)
        month = rng.choice(12, size=count, p=month_p)
        storms.append(np.column_stack([ce, cn, length, peak, month]))
        d2 = (east[:, None] - ce[None, :]) ** 2 + (north[:, None] - cn[None, :]) ** 2
        log_depth = (peak[None, :] - d2 / (2.0 * length[None, :] ** 2)).astype(np.float32)
        log_depth += (env.noise_sd * rng.standard_normal(log_depth.shape)).astype(np.float32)
        m = min(cap, count)
        if m:
            part = np.argpartition(-log_depth, m - 1, axis=1)[:, :m]
            values = np.take_along_axis(log_depth, part, axis=1)
            order = np.argsort(-values, axis=1, kind="stable")
            top[:, y, :m] = np.take_along_axis(values, order, axis=1)
            which[:, y, :m] = offset + np.take_along_axis(part, order, axis=1)
        offset += count
    table = np.concatenate(storms)
    flat = top.reshape(n, -1)
    threshold = -np.sort(-flat, axis=1)[:, keep_total - 1]
    kept = top >= threshold[:, None, None]
    per_year = kept.sum(-1)
    if (per_year >= cap).any():
        raise ValueError(f"A site kept {int(per_year.max())} events in one year, the cap; raise cap.")
    width = int(per_year.max())
    kept = kept[:, :, :width]
    log_depth = np.where(kept, top[:, :, :width], np.nan).astype(np.float64)
    ids = np.where(kept, which[:, :, :width], -1)
    # Each kept depth's probability under the field's own law: one less the expected yearly count above it over the rate
    # kept. The same map in every record, so a record's pooled depths vary as a sample's do.
    probability = 1.0 - exceedance_rate(env, log_depth) / float(env.rate)
    month = np.where(kept, table[np.maximum(ids, 0), 4].astype(np.int8), -1).astype(np.int8)
    # Width readings: a quarter of the four neighbours' log depth over the threshold, censored at 1 %, less the site's own.
    lags = np.array(LAG_LADDER) * env.cells(env.basin_km) * env.cell_km
    ce, cn, length, peak = (table[np.maximum(ids, 0), j] for j in range(4))
    noise = math.hypot(env.noise_sd, env.lnr_sd)
    lnr = np.full((n, lags.size, years, width), np.nan)
    own = log_depth - threshold[:, None, None]
    floor = math.log(0.01)
    for j, h in enumerate(lags):
        total = np.zeros(log_depth.shape)
        for de, dn in ((h, 0.0), (-h, 0.0), (0.0, h), (0.0, -h)):
            d2 = (east[:, None, None] + de - ce) ** 2 + (north[:, None, None] + dn - cn) ** 2
            other = peak - d2 / (2.0 * length ** 2) + noise * rng.standard_normal(log_depth.shape)
            total += np.maximum(other - threshold[:, None, None], floor)
        lnr[:, j] = np.where(kept, total / 4.0 - own, np.nan)
    return Field(on.astype(np.int64), east.astype(np.float64), north.astype(np.float64), probability, month, lnr, lags)


@dataclass(frozen=True)
class Scenario:
    """A planted difference.

    Parameters
    ----------
    name : str
        The scenario's name in the rows.
    attribute : str, default "none"
        ``"none"``, ``"lcv"``, ``"season"``, ``"width"`` or ``"level"``.
    steps : float, default 0.0
        The size of the step. ``lcv``: the 1 % annual growth factor is multiplied by ``(1 + TAU) ** steps`` at the same mean
        annual maximum. ``season``, ``width`` and ``level``: this many tolerances.
    share : float, default 0.5
        The share of the sites within the wall that are stepped: those farthest from the basin.
    sector : int, optional
        Step only the sites of this bearing sector (of eight, north first, clockwise) among those.
    """

    name: str
    attribute: str = "none"
    steps: float = 0.0
    share: float = 0.5
    sector: int | None = None

    def __post_init__(self) -> None:
        """Refuse an unknown attribute or a share outside (0, 1]."""
        if self.attribute not in ATTRIBUTES:
            raise ValueError(f"A scenario plants one of {ATTRIBUTES}; got {self.attribute!r}.")
        if not 0.0 < float(self.share) <= 1.0:
            raise ValueError(f"share must lie in (0, 1]; got {self.share!r}.")


def stepped_scale(a: float, k: float, rate: float, factor: float) -> float:
    """Return the generalized Pareto scale whose 1 % annual growth factor is ``factor`` times the base's.

    Bisection on ``exceedances.pot_growth`` between a fifth and five hundred times the base scale.

    Parameters
    ----------
    a, k : float
        The base scale over the threshold and the shape.
    rate : float
        Events a year.
    factor : float
        The ratio of the growth factors.

    Returns
    -------
    float
        The stepped scale.

    Raises
    ------
    ValueError
        If no scale in the bracket gives that growth factor.
    """
    aep = np.array([0.01])
    target = float(pot_growth(a, k, rate, aep)[0]) * float(factor)
    low, high = 0.2 * float(a), 500.0 * float(a)
    f_low, f_high = float(pot_growth(low, k, rate, aep)[0]) - target, float(pot_growth(high, k, rate, aep)[0]) - target
    if f_low * f_high > 0:
        raise ValueError(f"No scale between {low:g} and {high:g} multiplies the 1 % growth factor by {factor:g}.")
    for _ in range(80):
        middle = 0.5 * (low + high)
        if (float(pot_growth(middle, k, rate, aep)[0]) - target) * f_low > 0:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def planted_ratio(scenario: Scenario, stepped: np.ndarray, level_tolerance: float) -> np.ndarray:
    """Return the normalization ratio a normal grid of the planted world gives each site: the basin's level over the site's.

    Parameters
    ----------
    scenario : Scenario
        The planted difference.
    stepped : numpy.ndarray
        Booleans per site: the sites that take it (``world``).
    level_tolerance : float
        One step of a ``level`` scenario, as ``world`` was given it.

    Returns
    -------
    numpy.ndarray
        One over the level step at the stepped sites of a ``level`` scenario, 1 elsewhere: every other scenario keeps each
        site's mean annual maximum.

    Examples
    --------
    >>> planted_ratio(Scenario("level_2", "level", 2.0), np.array([False, True]), 1.25).tolist()
    [1.0, 0.64]
    """
    ratio = np.ones(np.asarray(stepped).shape, dtype=np.float64)
    if scenario.attribute == "level":
        ratio[np.asarray(stepped, dtype=bool)] = float(level_tolerance) ** -float(scenario.steps)
    return ratio


def _annual_maxima(events: np.ndarray) -> np.ndarray:
    """Return ``(sites, years)`` annual maxima, NaN where a year holds none."""
    out = np.where(np.isfinite(events), events, -np.inf).max(-1)
    return np.where(np.isfinite(out), out, np.nan)


def world(env: Environment, lay: layout_mod.Layout, record: Field, scenario: Scenario, *, lattice_km: float | None = None,
          share: float = 0.10, level_tolerance: float = 1.25, season_tolerance: float = 0.10, width_tolerance: float = 1.25,
          seed: int = 0) -> tuple[Sites, np.ndarray]:
    """Return a world's exceedance tables on a lattice and the sites stepped.

    Parameters
    ----------
    env : Environment
        The environment: its law is every unstepped site's.
    lay : layout.Layout
        The layout.
    record : Field
        The storm record.
    scenario : Scenario
        The planted difference.
    lattice_km : float, optional
        The lattice the tables are returned on: the fine one (default) or a coarser one, a subset of its sites.
    share : float, default 0.10
        The largest footprint share beyond the wall of a site that can be stepped.
    level_tolerance, season_tolerance, width_tolerance : float
        One step of a ``level``, ``season`` or ``width`` scenario.
    seed : int, default 0
        The seed of a season step's moved storms; stream ``synthetic-env/season``.

    Returns
    -------
    tuple
        ``(sites, stepped)``: the tables, and booleans per site.
    """
    n = record.placement.size
    distance = np.hypot(record.east, record.north)
    inside = lay.spill[record.placement] <= float(share)
    stepped = np.zeros(n, dtype=bool)
    if scenario.attribute != "none":
        limit = float(np.quantile(distance[inside], 1.0 - float(scenario.share)))
        stepped = inside & (distance >= limit)
        if scenario.sector is not None:
            turn = 2.0 * math.pi / 8
            sector = np.round(np.arctan2(record.east, record.north) / turn).astype(np.int64) % 8
            stepped &= sector == int(scenario.sector)
    a = np.full(n, float(env.a))
    level = np.ones(n)
    month, lnr = record.month, record.lnr
    base = env.u * (1.0 + env.a * gpa_reduced(record.probability, env.k))
    if scenario.attribute == "lcv" and stepped.any():
        a[stepped] = stepped_scale(env.a, env.k, env.rate, (1.0 + TAU) ** float(scenario.steps))
    events = env.u * (1.0 + a[:, None, None] * gpa_reduced(record.probability, env.k))
    if scenario.attribute == "lcv" and stepped.any():
        # The same mean annual maximum as the unstepped law, so the step is in the growth curve alone.
        level[stepped] = float(np.nanmean(_annual_maxima(base[stepped])) / np.nanmean(_annual_maxima(events[stepped])))
    elif scenario.attribute == "level":
        level[stepped] = float(level_tolerance) ** float(scenario.steps)
    elif scenario.attribute == "width":
        lnr = record.lnr / np.where(stepped, float(width_tolerance) ** float(scenario.steps), 1.0)[:, None, None, None]
    elif scenario.attribute == "season" and stepped.any():
        rng = generator(int(seed), "synthetic-env/season")
        held = month >= 0
        target = int(np.argmin(np.bincount(month[held].astype(np.int64), minlength=12)))
        move = (rng.uniform(size=month.shape) < float(season_tolerance) * float(scenario.steps)) & held & stepped[:, None, None] & (month != target)
        month = np.where(move, target, month).astype(np.int8)
    events = events * level[:, None, None]
    sites = Sites(events, month, lnr, record.lags_km, np.nanmin(events.reshape(n, -1), axis=1), float(env.rate), record.placement,
                  np.arange(1980, 1980 + int(env.years)))
    if lattice_km is not None and float(lattice_km) != float(env.lattice_km):
        on = set(layout_mod.lattice(lay, layout_mod.lattice_step(float(lattice_km), env.cell_km)).tolist())
        keep = np.array([int(p) in on for p in record.placement])
        return sites.subset(keep), stepped[keep]
    return sites, stepped


def profile(prepared: build_mod.Prepared) -> dict:
    """Return a prepared layout's calibration numbers, real or synthetic alike.

    Parameters
    ----------
    prepared : build.Prepared
        The layout.

    Returns
    -------
    dict
        Site counts, the mean and spread of the sites' L-CV of annual maxima, their regional L-skewness, the correlation
        of annual maxima between neighbours at one, two and four basin widths, and the basin's own storm values.
    """
    p = prepared
    maxima = p.summaries.maxima
    ratios = homogeneity.site_ratios(maxima[p.site_within])
    found = build_mod.rule(replace_settings(p, homogeneity_simulations=20), None)
    extent = math.sqrt(p.basin_area_km2)
    steps = [max(1, int(round(f * extent / p.settings.lattice_km))) for f in (1.0, 2.0, 4.0)]
    index = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(p.rows, p.columns, strict=True))}
    centred = maxima - np.nanmean(maxima, axis=1, keepdims=True)
    scaled = centred / np.nanstd(maxima, axis=1, keepdims=True)
    correlation = []
    for step in steps:
        pairs = [(i, index[(r, c + step)]) for (r, c), i in index.items() if (r, c + step) in index]
        value = float(np.nanmean([np.nanmean(scaled[i] * scaled[j]) for i, j in pairs[:: max(1, len(pairs) // 400)]])) if pairs else math.nan
        correlation.append(value)
    return {"sites": int(p.rows.size), "within_walls": int(p.site_within.sum()), "reference": int(p.site_reference.sum()),
            "lcv_mean": float(np.nanmean(ratios.l_cv)), "lcv_sd": float(np.nanstd(ratios.l_cv)), "t3_mean": float(np.nanmean(ratios.t3)),
            "correlation_at_basin_widths": {"1": correlation[0], "2": correlation[1], "4": correlation[2]},
            "basin": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in found.surface.basin.items()}}


def replace_settings(prepared: build_mod.Prepared, **changes) -> build_mod.Prepared:
    """Return a prepared layout with some settings changed that the preparation does not depend on.

    Parameters
    ----------
    prepared : build.Prepared
        The layout.
    **changes
        Settings of the rule (not ``share``, ``walls``, ``lattice_km``, ``smoothing_areas`` or ``sectors``, which the
        preparation reads).

    Returns
    -------
    build.Prepared
        The same shared state with the changed settings.

    Raises
    ------
    ValueError
        If a change names a setting the preparation reads.
    """
    fixed = {"share", "walls", "lattice_km", "smoothing_areas", "sectors"} & set(changes)
    if fixed:
        raise ValueError(f"{sorted(fixed)} are read by build.prepare; prepare the layout again with them.")
    return replace(prepared, settings=replace(prepared.settings, **changes))


def binomial_interval(hits: int, of: int, level: float = 0.95) -> tuple[float, float]:
    """Return the Wilson score interval of a share.

    Parameters
    ----------
    hits, of : int
        Successes and trials.
    level : float, default 0.95
        The interval's level.

    Returns
    -------
    tuple of float
        ``(low, high)``; ``(nan, nan)`` with no trials.
    """
    from pynumerics.distributions import standard_z

    if of <= 0:
        return math.nan, math.nan
    z = float(standard_z(0.5 + level / 2.0))
    p = hits / of
    centre = (p + z * z / (2 * of)) / (1 + z * z / of)
    half = z * math.sqrt(p * (1 - p) / of + z * z / (4 * of * of)) / (1 + z * z / of)
    return max(0.0, centre - half), min(1.0, centre + half)


# ---------------------------------------------------------------------------------------------------------------------
# The arms and the driver.
# ---------------------------------------------------------------------------------------------------------------------


def suite(env: Environment, *, subsamples: int = 30, stability_replicates: int = 100, step_replicates: int | None = None) -> list[dict]:
    """Return the arms of the verification lines on an environment.

    Parameters
    ----------
    env : Environment
        The environment.
    subsamples : int, default 30
        Year subsamples of the stability arms.
    stability_replicates : int, default 100
        The replicates the stability arms run on (the first ones).
    step_replicates : int, optional
        The replicates every arm but ``none`` and the stability arms runs on (the first ones); default all of them. The
        homogeneous arm carries the lines that are read as rates, which need more worlds than a paired comparison.

    Returns
    -------
    list of dict
        Each ``{"name", "scenario", "lattice_km", "settings", "subsamples", "replicates"}``: a scenario
        (``Scenario`` fields), the lattice, overrides of ``build.Settings`` and, where set, the most replicates run.
    """
    fine, coarse = float(env.lattice_km), float(env.coarse_km)

    def arm(name, scenario, lattice=fine, settings=None, sampled=0, replicates=step_replicates):
        return {"name": name, "scenario": asdict(scenario), "lattice_km": lattice, "settings": settings or {}, "subsamples": sampled,
                "replicates": replicates}

    none = Scenario("none")
    arms = [arm("none", none, replicates=None), arm("none@coarse", none, coarse)]
    for steps in (1.0, 2.0, 3.0, 4.0):
        arms.append(arm(f"lcv_{steps:g}", Scenario(f"lcv_{steps:g}", "lcv", steps)))
    arms.append(arm("lcv_2@coarse", Scenario("lcv_2", "lcv", 2.0), coarse))
    arms += [arm("lcv_2_quarter", Scenario("lcv_2_quarter", "lcv", 2.0, share=0.25)),
             arm("lcv_4_quarter", Scenario("lcv_4_quarter", "lcv", 4.0, share=0.25))]
    for attribute in ("season", "width", "level"):
        arms.append(arm(f"{attribute}_2", Scenario(f"{attribute}_2", attribute, 2.0)))
    raw = {"normalized": False}
    arms += [arm("none/raw", none, settings=raw), arm("level_2/raw", Scenario("level_2", "level", 2.0), settings=raw)]
    arms += [arm("none/stability", none, sampled=subsamples, replicates=stability_replicates),
             arm("lcv_2/stability", Scenario("lcv_2", "lcv", 2.0), sampled=subsamples, replicates=stability_replicates)]
    return arms


def _growth(maxima: np.ndarray, members: np.ndarray) -> float | None:
    """Return the GEV 1 % growth factor of some sites' regional ratios, or None."""
    if members.size < 2:
        return None
    try:
        regional = homogeneity.regional_ratios(homogeneity.site_ratios(maxima[members]))
        return float(homogeneity.growth_curve(build_mod.PARENT_FAMILY, regional, np.array([0.01]))[0])
    except (ValueError, ArithmeticError, RuntimeError):
        return None


def _bits(flags: np.ndarray) -> str:
    """Return booleans as packed hexadecimal."""
    return np.packbits(np.asarray(flags, dtype=bool)).tobytes().hex()


def replicate(env: Environment, lay: layout_mod.Layout, soft: np.ndarray, record: Field, arm: dict, seed: int) -> dict:
    """Run one arm on one storm record and return its row.

    Parameters
    ----------
    env : Environment
        The environment.
    lay : layout.Layout
        Its layout.
    soft : numpy.ndarray
        Every placement's soft spill.
    record : Field
        The storm record.
    arm : dict
        The arm (``suite``).
    seed : int
        The replicate's seed: the build's master seed and a season step's stream.

    Returns
    -------
    dict
        One row for ``score``.
    """
    start = time.perf_counter()
    scenario = Scenario(**arm["scenario"])
    settings = build_mod.Settings(**({"lattice_km": float(arm["lattice_km"]), "master_seed": int(seed), "sampling_resamples": 0} | arm["settings"]))
    level_step = float(settings.ratio_cap or 1.25) if settings.normalized else float(settings.tolerance_level)
    sites, stepped = world(env, lay, record, scenario, lattice_km=float(arm["lattice_km"]), share=settings.share, level_tolerance=level_step,
                           season_tolerance=settings.tolerance_season, width_tolerance=settings.tolerance_width, seed=seed)
    ratio = planted_ratio(scenario, stepped, level_step) if settings.normalized else None
    prepared = build_mod.prepare(lay, sites, float(env.basin_km) ** 2, settings, soft_spill=soft, ratio=ratio)
    result = build_mod.evaluate(prepared, sampling_resamples=int(arm.get("subsamples", 0)))
    found, p = result.rule, prepared
    maxima = p.summaries.maxima
    reach = np.zeros(p.rows.size, dtype=bool)
    reach[found.order] = True
    eligible = stepped & p.site_within
    # A stepped site beyond the smoothing radius from every unstepped one reads its own step in full.
    radius_steps = math.sqrt(settings.smoothing_areas * p.basin_area_km2 / math.pi) / settings.lattice_km
    deep = eligible.copy()
    if eligible.any() and (~stepped & p.site_within).any():
        from scipy.spatial import cKDTree

        tree = cKDTree(np.column_stack([p.rows, p.columns])[~stepped & p.site_within].astype(float))
        gap, _ = tree.query(np.column_stack([p.rows, p.columns])[eligible].astype(float))
        deep[np.flatnonzero(eligible)] = gap > radius_steps
    membership = result.membership
    sampled = bool(np.isfinite(membership).any())
    top = found.ladder[0] if found.ladder else {}
    row = {
        "arm": arm["name"], "scenario": scenario.name, "attribute": scenario.attribute, "steps": float(scenario.steps),
        "lattice_km": float(arm["lattice_km"]), "seed": int(seed), "normalized": bool(settings.normalized),
        "placements": int(lay.count), "kept": int(result.keep.sum()), "within": int(result.within.sum()),
        "keep_sha256": hashlib.sha256(np.flatnonzero(result.keep).astype(np.int64).tobytes()).hexdigest(), "keep_bits": _bits(result.keep),
        "contains": bool(result.keep[lay.home] and result.keep[result.reference].all()
                         and (not sampled or bool((membership[result.reference] >= 1.0).all()))),
        "across_wall": int((result.keep & (lay.spill > settings.share + layout_mod.SHARE_TOLERANCE)).sum()),
        "sites": int(p.rows.size), "sites_within": int(p.site_within.sum()), "candidates": int(found.candidate.sum()),
        "reachable": int(found.order.size), "domain_sites": int(found.site_keep.sum()), "envelope_sites": int(found.site_envelope.sum()),
        "accepted": bool(found.accepted), "whole": bool(found.site_keep.sum() == p.site_within.sum()),
        "family_kept": bool(found.domain_size == found.order.size), "selection": found.selection,
        "top_h1": top.get("h1"), "tests": len(found.ladder), "ladder": [[e["sites"], e["tested"], e["h1"]] for e in found.ladder],
        "beyond": {name: int((np.where(np.isfinite(v), v, 0.0)[p.site_within] > 1.0 + 1e-12).sum()) for name, v in found.surface.parts.items()},
        "stepped": int(eligible.sum()), "stepped_kept": int((found.site_keep & eligible).sum()),
        "stepped_reachable": int((reach & eligible).sum()), "stepped_reachable_kept": int((found.site_keep & reach & eligible).sum()),
        "stepped_deep": int(deep.sum()), "stepped_deep_kept": int((found.site_keep & deep).sum()),
        "unstepped": int((p.site_within & ~stepped).sum()), "unstepped_kept": int((found.site_keep & ~stepped).sum()),
        "parent": {k: result.parent[k] for k in ("growth", "lower_90", "upper_90", "simulated_sites", "copula", "freedom")},
        "homogeneity": None if result.homogeneity is None else {k: result.homogeneity[k] for k in ("h1", "h2", "h3", "discordant", "sites")}
        | {"z_gev": result.homogeneity["z"].get("GEV")},
        "growth": {"candidate": _growth(maxima, found.order), "grow": _growth(maxima, np.flatnonzero(found.site_keep)),
                   "core": _growth(maxima, np.flatnonzero(reach & ~stepped)), "reference": _growth(maxima, np.flatnonzero(p.site_reference))},
        "edges": [e["set_by"] for e in result.edges],
        "membership": ({"subsamples": int(result.subsamples), "unsettled": float(((membership > 0.1) & (membership < 0.9)).sum() / max(1, (membership > 0).sum())),
                        "always": int((membership >= 1.0).sum()), "ever": int((membership > 0).sum())} if sampled else None),
    }
    if scenario.attribute == "none":
        # The planted law's own annual maxima, pooled over every site of the record, for the truth of the growth curve.
        pooled = maxima[np.isfinite(maxima)]
        row["pooled"] = {"mean": float(pooled.mean()), "quantiles": [float(np.quantile(pooled, 1.0 - aep)) for aep in build_mod.AEPS]}
    if arm["name"] == "none" and result.parent["lower_90"]:
        # Beside the parent's bounds: the same sites joined by a Gaussian copula (Hosking and Wallis's section 6.4 as written).
        chosen = build_mod.bound_sites(p, found.site_keep)
        try:
            plain = homogeneity.growth_bounds(maxima[chosen], build_mod.PARENT_FAMILY, build_mod.AEPS, simulations=settings.homogeneity_simulations,
                                              seed=int(seed))
            scale = np.asarray(result.parent["growth"]) / plain.growth
            row["parent_gaussian"] = {"lower_90": (plain.lower * scale).tolist(), "upper_90": (plain.upper * scale).tolist()}
        except (ValueError, ArithmeticError, RuntimeError):
            row["parent_gaussian"] = None
    row["seconds"] = round(time.perf_counter() - start, 2)
    return row


_GEOMETRY: dict = {}
"""This process's layouts, by environment."""


def _work(env: Environment, index: int, arms: list[dict], seed: int) -> list[dict]:
    """Run every arm on replicate ``index``'s own storm record."""
    if env not in _GEOMETRY:
        _GEOMETRY[env] = geometry(env)
    lay, _, soft = _GEOMETRY[env]
    record = storm_field(env, lay, seed + index)
    rows = []
    for arm in arms:
        rows.append(replicate(env, lay, soft, record, arm, seed + index) | {"index": int(index)})
    return rows


def run(out: Path, env: Environment, arms: list[dict], *, replicates: int, seed: int, workers: int = 1, progress=print,
        code: str = "", recycle: int | None = None) -> list[dict]:
    """Run arms on independent storm records, streaming rows to ``out/rows.jsonl`` (a rerun resumes), and record ``out/run.json``.

    Replicate ``i`` draws the storm record of seed ``seed + i`` and runs every arm on it (an arm with ``replicates`` set
    runs on the first that many), with ``seed + i`` as the build's master seed.

    Parameters
    ----------
    out : pathlib.Path
        The folder.
    env : Environment
        The environment.
    arms : list of dict
        The arms (``suite``).
    replicates : int
        Storm records.
    seed : int
        The base seed.
    workers : int, default 1
        Worker processes, each started fresh (spawned) on every platform: the regional statistics run in the .NET
        runtime, which a process forked from one that has loaded it cannot use.
    progress : callable, default print
        Receives progress lines.
    code : str, optional
        The code's revision, recorded.
    recycle : int, optional
        Storm records a worker runs, on average, before fresh processes replace the pool, which bounds the memory a
        long run holds: the records run in batches of ``workers * recycle``, each on a pool of its own. Default None,
        one pool. A row depends on its record, its arm and the seed only, so the rows are the same.

    Returns
    -------
    list of dict
        Every row.

    Raises
    ------
    ValueError
        If ``out`` holds a run of another seed or environment.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    record = {"seed": int(seed), "replicates": int(replicates), "environment": asdict(env), "arms": arms, "code": code,
              "streams": {"storms": "synthetic-env/storms at seed + i", "season": "synthetic-env/season at seed + i",
                          "build": "master seed seed + i"}}
    run_file = out / "run.json"
    started = time.time()
    if run_file.exists():
        previous = json.loads(run_file.read_text(encoding="utf-8"))
        if previous.get("seed") != record["seed"] or previous.get("environment") != json.loads(json.dumps(asdict(env))):
            raise ValueError(f"{out} holds a run with another seed or environment; write to another folder.")
        record["seconds"] = previous.get("seconds", 0.0)
    rows_file = out / "rows.jsonl"
    rows = [json.loads(line) for line in rows_file.read_text(encoding="utf-8").splitlines() if line.strip()] if rows_file.exists() else []
    done = {(r["arm"], int(r["index"])) for r in rows}
    todo = []
    for i in range(int(replicates)):
        wanted = [arm for arm in arms if (arm.get("replicates") is None or i < int(arm["replicates"])) and (arm["name"], i) not in done]
        if wanted:
            todo.append((i, wanted))
    progress(f"{len(todo)} storm records to run on {workers} workers ({len(rows)} rows written)")
    begin = time.perf_counter()
    with rows_file.open("a", encoding="utf-8", newline="\n") as handle:
        def write(batch):
            for row in batch:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
            handle.flush()

        if workers <= 1:
            for n, (i, wanted) in enumerate(todo, 1):
                write(_work(env, i, wanted, seed))
                if n % 10 == 0:
                    progress(f"  {n} of {len(todo)} ({time.perf_counter() - begin:.0f} s)")
        else:
            # A whole pool is replaced, not a worker: a spawned pool whose workers all leave at their task limit
            # (max_tasks_per_child) can be left with tasks and no worker (seen on Python 3.14.3).
            batch = max(1, len(todo) if recycle is None else int(workers) * int(recycle))
            n = 0
            for first in range(0, len(todo), batch):
                with ProcessPoolExecutor(int(workers), mp_context=multiprocessing.get_context("spawn")) as pool:
                    futures = [pool.submit(_work, env, i, wanted, seed) for i, wanted in todo[first:first + batch]]
                    for future in as_completed(futures):
                        write(future.result())
                        n += 1
                        if n % 25 == 0 or n == len(todo):
                            progress(f"  {n} of {len(todo)} ({time.perf_counter() - begin:.0f} s)")
    record["seconds"] = round(float(record.get("seconds", 0.0)) + time.time() - started, 1)
    run_file.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# Scoring.
# ---------------------------------------------------------------------------------------------------------------------


def _share(hits: int, of: int) -> dict:
    low, high = binomial_interval(hits, of)
    return {"hits": int(hits), "of": int(of), "share": hits / of if of else None, "ci95": [low, high] if of else None}


def _unpacked(bits: str, count: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes.fromhex(bits), dtype=np.uint8))[:count].astype(bool)


def _agreement(first: list[dict], second: list[dict]) -> dict:
    """Return how far two arms' domains agree, paired by replicate: shared placements over the placements of either."""
    by_index = {int(r["index"]): r for r in second}
    shared = []
    for r in first:
        other = by_index.get(int(r["index"]))
        if other is None:
            continue
        a, b = _unpacked(r["keep_bits"], r["placements"]), _unpacked(other["keep_bits"], other["placements"])
        shared.append(float((a & b).sum() / max(1, (a | b).sum())))
    values = np.array(shared)
    return {"pairs": int(values.size), "mean": float(values.mean()) if values.size else None,
            "at_least_0.9": _share(int((values >= 0.9).sum()), int(values.size))}


WHOLE_SHARE = 0.70
"""Line 4: the share of homogeneous worlds whose whole region within the walls must be kept."""

KEPT_SHARE = 0.90
"""Line 4: the mean share of the region within the walls a homogeneous world must keep."""

BIAS_LIMIT = 0.03
"""Lines 5 and 9: the largest relative bias of a growth factor."""

JOIN_RATE = 0.01
"""Line 6: the share of worlds in which a site two tolerances away may join."""

SHARED_AREA = 0.90
"""Line 7: the share of their placements two lattices' domains must have in common, in ``SHARED_AREA`` of the pairs."""

LIBERAL = 1.5
"""Lines 9 and 11: the most a rate may exceed its nominal value, as a factor (Bradley's liberal criterion)."""

TEST_LEVEL = 0.05
"""The level of every graded test, one-sided."""


def _more(hits: int, of: int, value: float) -> dict:
    """Return the exact binomial test that a share exceeds ``value``: the null is a share at or below it."""
    from pynumerics.distributions import Binomial

    p = 1.0 if hits <= 0 or of <= 0 else float(1.0 - Binomial(float(value), int(of)).cdf(int(hits) - 1))
    return _share(hits, of) | {"null": f"share <= {value:g}", "p": p, "passed": bool(p < TEST_LEVEL)}


def _less(hits: int, of: int, value: float) -> dict:
    """Return the exact binomial test that a share is below ``value``: the null is a share at or above it."""
    from pynumerics.distributions import Binomial

    p = 1.0 if of <= 0 else float(Binomial(float(value), int(of)).cdf(int(hits)))
    return _share(hits, of) | {"null": f"share >= {value:g}", "p": p, "passed": bool(p < TEST_LEVEL)}


def _mean(values, *, above: float | None = None, below: float | None = None) -> dict:
    """Return a mean over worlds with its one-sided 95 % bounds, and whether it is shown above and below the limits given."""
    from pynumerics.distributions import standard_z

    x = np.asarray(values, dtype=np.float64)
    n = int(x.size)
    mean = float(x.mean()) if n else math.nan
    error = float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else math.nan
    z = float(standard_z(1.0 - TEST_LEVEL))
    low, high = mean - z * error, mean + z * error
    out = {"replicates": n, "mean": mean, "standard_error": error, "lower_95": low, "upper_95": high}
    if above is not None or below is not None:
        nulls = ([f"mean <= {above:g}"] if above is not None else []) + ([f"mean >= {below:g}"] if below is not None else [])
        out |= {"null": " or ".join(nulls),
                "passed": bool(n > 1 and (above is None or low > above) and (below is None or high < below))}
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in out.items()}


def score(rows: list[dict], *, truth=None) -> dict:
    """Return the verification lines read from a run's rows.

    Every graded line is a requirement the rule must be shown to meet: its null hypothesis is that the requirement
    fails, and the line passes when that null is rejected at the 5 % level, one-sided (an exact binomial test of a share,
    a normal bound over worlds of a mean). A line with several parts passes when every part does.

    - **1** and **3** are invariants: one world outside them fails.
    - **4**: homogeneous worlds keep the whole region within the walls in more than ``WHOLE_SHARE`` of worlds and more than
      ``KEPT_SHARE`` of it on average.
    - **5**: at every size of a growth-curve step, the domain's 1 % growth factor is within ``BIAS_LIMIT`` of the planted
      law's on average, and its squared error is below the reference disc's, world by world.
    - **6**: a site two tolerances away in a storm characteristic joins in fewer than ``JOIN_RATE`` of worlds.
    - **7**: the domains of two lattices share ``SHARED_AREA`` of their placements in more than ``SHARED_AREA`` of pairs.
    - **9**: the parent's growth factors are within ``BIAS_LIMIT`` of the planted law's on average.
    - **9b**, graded on its own (``graded["bounds"]``, outside the domain's verdict): the parent's 90 % bounds miss the
      truth in fewer than ``LIBERAL`` times 10 % of worlds, at every probability. A world with no bounds counts as a miss.
    - **11**: in homogeneous worlds the values read against the search do not signal more often than ``LIBERAL`` times
      their nominal rates. A world in which no region was accepted has no such value and counts as a signal.

    Lines 8 and 10, and the parts of lines 5, 9, 9b and 11 named ``reported``, are measured and not graded.

    Parameters
    ----------
    rows : list of dict
        The rows of ``run``.
    truth : array_like, optional
        The planted law's growth factors at ``build.AEPS`` (``planted_growth``). Default the growth factors pooled over
        every unstepped record of the rows, which carry those records' own sampling error.

    Returns
    -------
    dict
        ``lines`` (by line number: the measured values and, for a graded line, ``passed``), ``truth`` (the planted
        law's growth factors, those used and those pooled over the unstepped records), ``arms`` (each arm's summary) and
        ``graded`` (the domain's graded lines present, whether each passed, and whether all did; under ``bounds``,
        whether line 9b was read and whether it passed).
    """
    from pynumerics.distributions import standard_cdf

    by_arm: dict[str, list[dict]] = {}
    for row in rows:
        by_arm.setdefault(row["arm"], []).append(row)
    aeps = build_mod.AEPS.tolist()
    base = [r for r in by_arm.get("none", []) if r.get("pooled")]
    pooled = None
    if base:
        mean = float(np.mean([r["pooled"]["mean"] for r in base]))
        pooled = [float(np.mean([r["pooled"]["quantiles"][j] for r in base]) / mean) for j in range(len(aeps))]
    truth = pooled if truth is None else [float(v) for v in np.asarray(truth, dtype=np.float64).ravel()]
    arms = {}
    for name, items in sorted(by_arm.items()):
        n = len(items)
        kept = np.array([r["domain_sites"] / max(1, r["sites_within"]) for r in items])
        stepped = np.array([r["stepped_kept"] / r["stepped"] for r in items if r["stepped"]])
        h1 = np.array([r["top_h1"] for r in items if r["top_h1"] is not None], dtype=float)
        arms[name] = {
            "replicates": n, "kept_share_mean": float(kept.mean()), "whole": _share(sum(r["whole"] for r in items), n),
            "top_h1": {"mean": float(h1.mean()) if h1.size else None, "at_least_1": _share(int((h1 >= 1).sum()), int(h1.size)),
                       "at_least_2": _share(int((h1 >= 2).sum()), int(h1.size))},
            "tests_mean": float(np.mean([r["tests"] for r in items])), "seconds_median": float(np.median([r["seconds"] for r in items])),
            "stepped_kept_mean": float(stepped.mean()) if stepped.size else None,
            "stepped_four_fifths_out": _share(int((stepped <= 0.2).sum()), int(stepped.size)) if stepped.size else None,
            "beyond_any": {key: _share(sum(r["beyond"].get(key, 0) > 0 for r in items), n) for key in sorted({k for r in items for k in r["beyond"]})},
        }
    lines: dict = {}
    every = rows
    lines["1"] = {"claim": "the domain holds the basin and its reference disc", **_share(sum(r["contains"] for r in every), len(every))}
    lines["1"]["passed"] = lines["1"]["hits"] == lines["1"]["of"]
    lines["3"] = {"claim": "no placement across a hard barrier joins", "placements_across": int(sum(r["across_wall"] for r in every)),
                  "runs": len(every)}
    lines["3"]["passed"] = lines["3"]["placements_across"] == 0
    if "none" in by_arm:
        items = by_arm["none"]
        whole = _more(sum(r["whole"] for r in items), len(items), WHOLE_SHARE)
        kept = _mean([r["domain_sites"] / max(1, r["sites_within"]) for r in items], above=KEPT_SHARE)
        lines["4"] = {"claim": "homogeneous worlds keep the whole region within the walls", "whole": whole, "kept_share": kept,
                      "kept_share_mean": kept["mean"], "passed": bool(whole["passed"] and kept["passed"])}

    def errors(items: list[dict], domain: str) -> np.ndarray:
        return np.array([math.nan if r["growth"][domain] is None else r["growth"][domain] / truth[-1] - 1.0 for r in items])

    line5 = {}
    for steps in (1, 2, 3, 4):
        items = by_arm.get(f"lcv_{steps}", [])
        if not items or truth is None:
            continue
        grow, reference, candidate = errors(items, "grow"), errors(items, "reference"), errors(items, "candidate")
        both = np.isfinite(grow) & np.isfinite(reference)
        every_domain = both & np.isfinite(candidate)
        # Among the stepped sites that could have joined: a site no path reaches is left out whatever the test says.
        out = np.array([1.0 - r["stepped_reachable_kept"] / max(1, r["stepped_reachable"]) for r in items])
        bias = _mean(grow[both], above=-BIAS_LIMIT, below=BIAS_LIMIT)
        gain = _mean(reference[both] ** 2 - grow[both] ** 2, above=0.0)
        line5[str(steps)] = {
            "replicates": int(both.sum()), "unread": int((~both).sum()), "bias": bias, "squared_error_below_reference": gain,
            "rmse": {"grow": float(np.sqrt((grow[both] ** 2).mean())), "reference": float(np.sqrt((reference[both] ** 2).mean())),
                     "candidate": float(np.sqrt((candidate[every_domain] ** 2).mean())) if every_domain.any() else None},
            "passed": bool(bias["passed"] and gain["passed"] and not (~both).any()),
            "reported": {"squared_error_below_candidate": _mean(candidate[every_domain] ** 2 - grow[every_domain] ** 2),
                         "candidate_bias": _mean(candidate[every_domain]),
                         "four_fifths_out": _share(int((out >= 0.8).sum()), int(out.size)), "left_out_mean": float(out.mean()),
                         "unstepped_kept_mean": float(np.mean([r["unstepped_kept"] / max(1, r["unstepped"]) for r in items])),
                         "top_h1_at_least_1": _share(sum((r["top_h1"] or 0.0) >= 1.0 for r in items), len(items)),
                         "top_h1_at_least_2": _share(sum((r["top_h1"] or 0.0) >= 2.0 for r in items), len(items))}}
    if line5:
        lines["5"] = {"claim": "with a growth-curve step in the region, the domain's 1 % growth factor is unbiased and closer than the reference disc's",
                      "by_steps": line5}
        if all(str(steps) in line5 for steps in (1, 2, 3, 4)):
            lines["5"]["passed"] = all(v["passed"] for v in line5.values())
    line6 = {}
    for attribute in ("season", "width", "level"):
        items = by_arm.get(f"{attribute}_2", [])
        if items:
            joined = sum(r["stepped_deep_kept"] > 0 for r in items)
            line6[attribute] = {"worlds_joined": _less(joined, len(items), JOIN_RATE),
                                "stepped_kept_mean": float(np.mean([r["stepped_kept"] / max(1, r["stepped"]) for r in items]))}
    if line6:
        lines["6"] = {"claim": "a step of two tolerances in a storm characteristic does not join", "by_attribute": line6}
        if len(line6) == 3:
            lines["6"]["passed"] = all(v["worlds_joined"]["passed"] for v in line6.values())
    line7 = {}
    for fine, coarse in (("none", "none@coarse"), ("lcv_2", "lcv_2@coarse")):
        if fine in by_arm and coarse in by_arm:
            agreed = _agreement(by_arm[fine], by_arm[coarse])
            at_least = agreed.pop("at_least_0.9")
            line7[fine] = agreed | {"at_least_0.9": _more(at_least["hits"], at_least["of"], SHARED_AREA)}
    if line7:
        lines["7"] = {"claim": "the domain repeats across lattices", "by_scenario": line7}
        if len(line7) == 2:
            lines["7"]["passed"] = all(v["at_least_0.9"]["passed"] for v in line7.values())
    line8 = {}
    for name in ("none/stability", "lcv_2/stability"):
        items = [r for r in by_arm.get(name, []) if r.get("membership")]
        if items:
            unsettled = np.array([r["membership"]["unsettled"] for r in items])
            line8[name] = {"replicates": len(items), "unsettled_mean": float(unsettled.mean()), "unsettled_median": float(np.median(unsettled)),
                           "unsettled_q90": float(np.quantile(unsettled, 0.9))}
    if line8:
        lines["8"] = {"claim": "the domain is stable over subsamples of years", "by_arm": line8}
    if truth and "none" in by_arm:
        fitted = [r for r in by_arm["none"] if r["parent"]["growth"]]
        every = len(by_arm["none"])
        error_all = np.array([r["parent"]["growth"] for r in fitted]) / np.array(truth) - 1.0
        bias = [_mean(error_all[:, j], above=-BIAS_LIMIT, below=BIAS_LIMIT) for j in range(len(aeps))]
        lines["9"] = {"claim": "the regional parent's growth factors are unbiased", "aeps": aeps, "truth": truth,
                      "bias": error_all.mean(0).tolist(), "rmse": np.sqrt((error_all ** 2).mean(0)).tolist(),
                      "bias_tests": bias, "replicates": len(fitted), "unread": every - len(fitted),
                      "passed": bool(len(fitted) == every and all(t["passed"] for t in bias)),
                      "reported": {"log_growth_sd": np.log(error_all + 1.0).std(0, ddof=1).tolist()}}
        # A record with no bounds states no interval: it counts with the records whose interval misses the truth.
        items = [r for r in fitted if r["parent"]["lower_90"]]
        growth = np.array([r["parent"]["growth"] for r in items])
        low, high = np.array([r["parent"]["lower_90"] for r in items]), np.array([r["parent"]["upper_90"] for r in items])
        error = growth / np.array(truth) - 1.0
        covered = (low <= np.array(truth)) & (np.array(truth) <= high)
        n = len(items)
        cover = [_more(int(covered[:, j].sum()), every, 1.0 - LIBERAL * 0.10) for j in range(len(aeps))]
        freedoms = np.array([math.inf if r["parent"].get("freedom") is None else float(r["parent"]["freedom"]) for r in items])
        lines["9b"] = {"claim": "the share of records whose 90 % interval contains the planted growth factor is not below 85 %", "aeps": aeps,
                       "coverage": (covered.sum(0) / every).tolist(), "coverage_tests": cover, "replicates": every, "unread": every - n,
                       "passed": bool(all(t["passed"] for t in cover)),
                       "reported": {"coverage_band_at_0.90": [float(v) for v in _binomial_band(n, 0.90)],
                                    "truth_below": (np.array(truth) < low).mean(0).tolist(), "truth_above": (np.array(truth) > high).mean(0).tolist(),
                                    "half_width_mean": (np.log(high / low) / 2.0).mean(0).tolist(),
                                    "simulated_sites_mean": float(np.mean([r["parent"].get("simulated_sites") or 0 for r in items])),
                                    "one_site_share": float(np.mean([(r["parent"].get("simulated_sites") or 0) == 1 for r in items])),
                                    "freedom_quartiles": [float(v) for v in np.quantile(np.minimum(freedoms, 1000.0), [0.25, 0.5, 0.75])],
                                    "gaussian_share": float(np.isinf(freedoms).mean())}}
        plain = [r for r in items if r.get("parent_gaussian")]
        if plain:
            p_low, p_high = np.array([r["parent_gaussian"]["lower_90"] for r in plain]), np.array([r["parent_gaussian"]["upper_90"] for r in plain])
            lines["9b"]["reported"]["gaussian_copula"] = {
                "replicates": len(plain), "coverage": ((p_low <= np.array(truth)) & (np.array(truth) <= p_high)).mean(0).tolist(),
                "truth_above": (np.array(truth) > p_high).mean(0).tolist(), "half_width_mean": (np.log(p_high / p_low) / 2.0).mean(0).tolist()}
        # What the search does to the parent: the worlds whose family was kept whole beside the worlds H1 cut.
        by_search = {}
        for label, keep in (("whole", True), ("cut", False)):
            chosen = np.array([bool(r.get("family_kept")) == keep for r in items])
            if chosen.any():
                by_search[label] = {"replicates": int(chosen.sum()), "bias": error[chosen].mean(0).tolist(),
                                    "rmse": np.sqrt((error[chosen] ** 2).mean(0)).tolist(), "coverage": covered[chosen].mean(0).tolist()}
        lines["9b"]["reported"]["by_search"] = by_search
    if truth:
        cost = {}
        for name, items in sorted(by_arm.items()):
            if "@" in name or "/" in name:
                continue
            entry = {}
            for domain in ("candidate", "grow", "core", "reference"):
                values = errors(items, domain)
                values = values[np.isfinite(values)]
                if values.size:
                    entry[domain] = {"bias": float(values.mean()), "rmse": float(np.sqrt((values ** 2).mean()))}
            cost[name] = entry
        lines["10"] = {"claim": "what the heterogeneity a domain holds costs the 1 % growth factor at the basin", "by_arm": cost}
    line11 = {}
    for name, items in sorted(by_arm.items()):
        read = [r for r in items if (r.get("selection") or {}).get("h1_selected") is not None and r.get("homogeneity")]
        if "@" in name or "/" in name or not read:
            continue
        own = np.array([r["homogeneity"]["h1"] for r in read], dtype=float)
        selected = np.array([r["selection"]["h1_selected"] for r in read], dtype=float)
        cut = np.array([r["selection"]["cut_p"] for r in read], dtype=float)
        line11[name] = {
            "replicates": len(read), "unread": len(items) - len(read),
            "h1": {"mean": float(own.mean()), "sd": float(own.std(ddof=1)), "at_least_1": _share(int((own >= 1).sum()), own.size)},
            "h1_selected": {"mean": float(selected.mean()), "sd": float(selected.std(ddof=1)),
                            "at_least_1": _share(int((selected >= 1).sum()), selected.size),
                            "at_least_2": _share(int((selected >= 2).sum()), selected.size)},
            "family_kept": _share(sum(bool(r.get("family_kept")) for r in read), len(read)),
            "whole_kept_expected": float(np.mean([r["selection"]["whole_kept"] for r in read])),
            "cut_p": {"median": float(np.median(cut)), "at_most_0.16": _share(int((cut <= 0.16).sum()), cut.size),
                      "at_most_0.05": _share(int((cut <= 0.05).sum()), cut.size)},
        }
    if line11:
        lines["11"] = {"claim": "in homogeneous worlds the values read against the search signal no more often than their nominal rates allow",
                       "by_arm": line11}
        if "none" in line11:
            # A world with no value read against the search accepted no region: it counts as a signal in every test.
            entry = line11["none"]
            unread = entry["unread"]
            n = entry["replicates"] + unread
            expected_cut = 1.0 - entry["whole_kept_expected"]
            tests = {
                "h1_selected_at_least_1": _less(entry["h1_selected"]["at_least_1"]["hits"] + unread, n, LIBERAL * float(standard_cdf(-1.0))),
                "h1_selected_at_least_2": _less(entry["h1_selected"]["at_least_2"]["hits"] + unread, n, LIBERAL * float(standard_cdf(-2.0))),
                "cut_p_at_most_0.16": _less(entry["cut_p"]["at_most_0.16"]["hits"] + unread, n, LIBERAL * 0.16),
                "cut_p_at_most_0.05": _less(entry["cut_p"]["at_most_0.05"]["hits"] + unread, n, LIBERAL * 0.05),
                "family_cut": _less(n - entry["family_kept"]["hits"], n, min(1.0, LIBERAL * expected_cut)),
            }
            lines["11"] |= {"tests": tests, "passed": bool(all(t["passed"] for t in tests.values()))}
    graded = {number: bool(lines[number]["passed"]) for number in ("1", "3", "4", "5", "6", "7", "9", "11") if "passed" in lines.get(number, {})}
    bounds = lines.get("9b", {})
    return {"lines": lines, "truth": {"aeps": aeps, "growth": truth, "pooled": pooled}, "arms": arms,
            "graded": {"lines": graded, "complete": len(graded) == 8, "passed": bool(len(graded) == 8 and all(graded.values())),
                       "bounds": {"read": "passed" in bounds, "passed": bool(bounds.get("passed", False))}}}


def _binomial_band(n: int, p: float, level: float = 0.95) -> tuple[float, float]:
    """Return the central band of a binomial share of ``n`` trials at probability ``p``."""
    from pynumerics.distributions import Binomial

    tail = (1.0 - level) / 2.0
    trials = Binomial(float(p), int(n))
    return float(trials.inverse_cdf(tail) / n), float(trials.inverse_cdf(1.0 - tail) / n)


def main(argv: list[str] | None = None) -> int:
    """Run the verification arms on a preset environment and write ``rows.jsonl``, ``run.json`` and ``score.json``.

    Parameters
    ----------
    argv : list of str, optional
        The arguments; default the command line's.

    Returns
    -------
    int
        0 when the run completed.
    """
    parser = argparse.ArgumentParser(prog="python -m stochastics.domain.grow.synthetic_env", description=main.__doc__.splitlines()[0])
    parser.add_argument("--preset", required=True, choices=sorted(PRESETS))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--replicates", type=int, default=2000, help="storm records; the homogeneous arm runs on all of them")
    parser.add_argument("--step-replicates", type=int, default=500, help="the records every other arm runs on (the first ones)")
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--subsamples", type=int, default=30)
    parser.add_argument("--stability-replicates", type=int, default=100)
    parser.add_argument("--arms", default="", help="comma-separated arm names; default every arm")
    parser.add_argument("--code", default="")
    parser.add_argument("--recycle", type=int, default=None, help="storm records a worker runs, on average, before a fresh pool replaces it")
    args = parser.parse_args(argv)
    env = PRESETS[args.preset]
    arms = suite(env, subsamples=args.subsamples, stability_replicates=args.stability_replicates,
                 step_replicates=min(args.step_replicates, args.replicates))
    if args.arms:
        wanted = set(args.arms.split(","))
        unknown = wanted - {arm["name"] for arm in arms}
        if unknown:
            parser.error(f"unknown arms {sorted(unknown)}")
        arms = [arm for arm in arms if arm["name"] in wanted]
    rows = run(args.out, env, arms, replicates=args.replicates, seed=args.seed, workers=args.workers, code=args.code, recycle=args.recycle)
    read = score(rows, truth=planted_growth(env, build_mod.AEPS))
    (args.out / "score.json").write_text(json.dumps(read, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
