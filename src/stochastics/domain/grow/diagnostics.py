"""Homogeneity diagnostics of any transposition domain: GROW's, SLAM's or a hand-drawn one, read on the same sites alike.

``diagnose`` scores a set of placements of a prepared layout (``build.prepare``) on the measures GROW decides with and on
measures that decide nothing, so domains drawn by different rules can be compared on one footing:

- **Hosking and Wallis's measures.** ``H1``, ``H2``, ``H3``, ``Z`` and the discordant sites of the domain's sites, thinned
  as the build thins a region, on their annual maxima, simulated with correlated sites (``homogeneity.regional_test``).
- **Storm character.** Each characteristic's distance from the basin's own value in tolerances (``similarity.surface``):
  the median, the 95th percentile and the largest over the domain's sites, and the share of sites beyond one tolerance.
- **Hard limits.** The domain's placements with more than the share of their footprint across the hard barrier, and the
  range of the normalization ratio over the domain's sites.
- **Information.** Placements, lattice sites, the effective number of independent sites of the domain's correlated annual
  maxima (``effective_sites``) and the record's years.
- **Trend** (reported). The Mann-Kendall test and Sen's slope of the domain's regional series of annual maxima, each site's
  annual maximum over its own mean annual maximum averaged over the domain's sites. The average carries the sites'
  cross-correlation into one series, so the test has the size of one series; the years are taken as serially independent.
- **Parent.** The GEV growth factors of the domain's regional L-moment ratios.

``placements_in_polygon`` and ``placements_of_region`` turn a hand-drawn polygon and a valid-placement region into the
layout's placements.

References: Hosking, J.R.M., Wallis, J.R. (1997), Regional Frequency Analysis: An Approach Based on L-Moments, Cambridge
University Press; Mann, H.B. (1945), Nonparametric tests against trend, Econometrica 13(3); Kendall, M.G. (1975), Rank
Correlation Methods, 4th edition, Griffin; Sen, P.K. (1968), Estimates of the regression coefficient based on Kendall's
tau, Journal of the American Statistical Association 63(324).
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from stochastics.domain.grow import build as build_mod
from stochastics.domain.grow import homogeneity, similarity
from stochastics.domain.grow import layout as layout_mod

__all__ = ["diagnose", "effective_sites", "mann_kendall", "placements_in_polygon", "placements_of_region"]


def placements_in_polygon(layout: layout_mod.Layout, polygon, *, tolerance: float = 1e-9) -> np.ndarray:
    """Return the placements whose whole footprint lies inside a polygon (a hand-drawn domain), connected to the basin.

    A placement is inside when the weight share of its footprint outside the polygon is at most ``tolerance``
    (``layout.outside_coverage`` and ``layout.respill``, the spill share against the polygon).

    Parameters
    ----------
    layout : layout.Layout
        The placements.
    polygon : shapely.Geometry or stochastics.geometry.Polygon
        The domain, in the grid's coordinates; a shapely geometry is closed into the package's polygon
        (``barrier.permitted_polygon``, every part kept).
    tolerance : float, default 1e-9
        The largest footprint share outside allowed.

    Returns
    -------
    numpy.ndarray
        Booleans, one per placement; the component holding the basin's own placement.
    """
    from stochastics.geometry import Polygon
    from stochastics.domain.grow.barrier import permitted_polygon

    region = polygon if isinstance(polygon, Polygon) else permitted_polygon(polygon, min_part_km2=0.0)
    outside = layout_mod.outside_coverage(region, layout.grid)
    inside = layout_mod.respill(layout, outside).spill <= float(tolerance)
    return layout_mod.connected(layout, inside) if inside[layout.home] else inside


def placements_of_region(layout: layout_mod.Layout, region) -> np.ndarray:
    """Return the placements a valid-placement region holds (``geometry.placements.ValidPlacementRegion`` on the same grid).

    Parameters
    ----------
    layout : layout.Layout
        The placements.
    region : ValidPlacementRegion
        The region; its placement indices are flat indices of the shifted anchor cell.

    Returns
    -------
    numpy.ndarray
        Booleans, one per placement.

    Raises
    ------
    ValueError
        If the region is on another grid's shape.
    """
    from stochastics.geometry.placements import watershed_anchor

    if tuple(region.grid.shape) != tuple(layout.grid.shape):
        raise ValueError(f"The region is on a {region.grid.shape} grid and the layout on {layout.grid.shape}; give both on one grid.")
    anchor_row, anchor_column = watershed_anchor(layout.mask)
    flat = (anchor_row + layout.row_shift) * layout.grid.columns + anchor_column + layout.column_shift
    return np.isin(flat, np.asarray(region.placement_indices, dtype=np.int64))


def mann_kendall(series: np.ndarray, years: np.ndarray | None = None) -> dict:
    """Return the Mann-Kendall test and Sen's slope of one series.

    Parameters
    ----------
    series : numpy.ndarray
        Values by year; NaN years are left out.
    years : numpy.ndarray, optional
        The years; default 0, 1, ...

    Returns
    -------
    dict
        ``n``, ``s``, ``tau`` (Kendall's), ``z``, ``p`` (two-sided, normal approximation with the ties' variance and the
        continuity correction) and ``sen_slope`` (per year); NaN where fewer than three values are finite.
    """
    from pynumerics.distributions import standard_cdf

    y = np.asarray(series, float)
    t = np.arange(y.size, dtype=float) if years is None else np.asarray(years, float)
    keep = np.isfinite(y)
    y, t = y[keep], t[keep]
    n = y.size
    if n < 3:
        return {"n": int(n), "s": math.nan, "tau": math.nan, "z": math.nan, "p": math.nan, "sen_slope": math.nan}
    i, j = np.triu_indices(n, 1)
    sign = np.sign(y[j] - y[i])
    s = float(sign.sum())
    _, counts = np.unique(y, return_counts=True)
    variance = (n * (n - 1) * (2 * n + 5) - float((counts * (counts - 1) * (2 * counts + 5)).sum())) / 18.0
    z = 0.0 if s == 0 or variance <= 0 else (s - math.copysign(1.0, s)) / math.sqrt(variance)
    with np.errstate(divide="ignore", invalid="ignore"):
        slopes = (y[j] - y[i]) / (t[j] - t[i])
    return {"n": int(n), "s": s, "tau": s / (0.5 * n * (n - 1)), "z": float(z), "p": float(2.0 * standard_cdf(-abs(z))),
            "sen_slope": float(np.median(slopes[np.isfinite(slopes)]))}


def effective_sites(maxima: np.ndarray) -> float:
    """Return the effective number of independent sites of correlated annual maxima, ``n / (1 + (n - 1) rho)``.

    ``rho`` is the mean pairwise correlation of the sites' annual maxima over the years both hold, floored at 0: the design
    effect of a mean over equally correlated sites. Times the events a year it is the effective storms a year a domain
    pools.

    Parameters
    ----------
    maxima : numpy.ndarray
        ``(sites, years)`` annual maxima, NaN where absent.

    Returns
    -------
    float
        The effective number of sites; NaN with fewer than two sites.
    """
    x = np.asarray(maxima, float)
    n = x.shape[0]
    if n < 2:
        return math.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        centred = x - np.nanmean(x, axis=1, keepdims=True)
        scaled = centred / np.nanstd(x, axis=1, keepdims=True)
    filled = np.where(np.isfinite(scaled), scaled, 0.0)
    counts = np.isfinite(scaled).astype(float)
    pairs = counts @ counts.T
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = (filled @ filled.T) / pairs
    upper = correlation[np.triu_indices(n, 1)]
    rho = float(np.nanmean(upper)) if np.isfinite(upper).any() else 0.0
    return float(n / (1.0 + (n - 1) * max(rho, 0.0)))


def diagnose(prepared: build_mod.Prepared, keep: np.ndarray, *, years: np.ndarray | None = None, seed: int | None = None) -> dict:
    """Return the diagnostics of a set of placements of a prepared layout.

    Parameters
    ----------
    prepared : build.Prepared
        The layout's shared state (``build.prepare``): its sites, walls, smoothing and settings.
    keep : numpy.ndarray
        Booleans per placement: the domain, however it was drawn.
    years : numpy.ndarray, optional
        The record as positions of water years; default every year.
    seed : int, optional
        The seed of the simulated regions; default the settings' master seed.

    Returns
    -------
    dict
        ``placements``, ``sites``, ``across_hard_barrier`` (placements, their share, the mean and largest spill share),
        ``homogeneity`` (``build``'s measures, or None with too few sites), ``similarity`` (per characteristic: ``median``,
        ``q95``, ``max`` and ``beyond``, the share of sites beyond one tolerance), ``ratio`` (the smallest, median and
        largest normalization ratio), ``effective_sites``, ``years``, ``trend`` (``mann_kendall`` of the regional series)
        and ``parent`` (the GEV growth factors at ``build.AEPS``, or None).

    Raises
    ------
    ValueError
        If ``keep`` is not one boolean per placement, or the domain holds no site.
    """
    p, s = prepared, prepared.settings
    keep = np.asarray(keep, dtype=bool)
    if keep.shape != (p.layout.count,):
        raise ValueError(f"keep must hold one boolean per placement ({p.layout.count}); got shape {keep.shape}.")
    index = np.arange(p.summaries.year_count) if years is None else np.asarray(years, dtype=np.int64)
    members = np.flatnonzero(keep[p.sites.placement])
    if members.size == 0:
        raise ValueError("The domain holds no lattice site of the layout.")
    master = s.master_seed if seed is None else int(seed)
    maxima = p.summaries.maxima[:, index]
    chosen, _, test = build_mod._test(p, members, maxima, master)
    surface = similarity.surface(p.summaries.readings(index), p.weights, p.home_site, p.site_within, p.summaries.lags_km, s.tolerances(),
                                 normalized=s.normalized, ratio=p.ratio, elevation_m=p.elevation_m, soft_spill=p.soft_spill,
                                 soft_penalty=s.soft_penalty)
    parts = {}
    for name, values in surface.parts.items():
        held = values[members]
        held = held[np.isfinite(held)]
        parts[name] = ({"median": float(np.median(held)), "q95": float(np.quantile(held, 0.95)), "max": float(held.max()),
                        "beyond": float((held > 1.0 + 1e-12).mean())} if held.size else None)
    ratio = surface.ratio[members] if surface.ratio is not None else np.array([])
    ratio = ratio[np.isfinite(ratio)]
    spill = p.layout.spill[keep]
    across = spill > s.share + layout_mod.SHARE_TOLERANCE
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        regional = np.nanmean(maxima[members] / np.nanmean(maxima[members], axis=1, keepdims=True), axis=0)
    parent = None
    try:
        ratios = homogeneity.regional_ratios(homogeneity.site_ratios(maxima[members]))
        parent = {"family": build_mod.PARENT_FAMILY, "aeps": build_mod.AEPS.tolist(),
                  "growth": homogeneity.growth_curve(build_mod.PARENT_FAMILY, ratios, build_mod.AEPS).tolist()}
    except (ValueError, ArithmeticError, RuntimeError):
        pass
    return {
        "placements": int(keep.sum()), "sites": int(members.size),
        "across_hard_barrier": {"placements": int(across.sum()), "share": float(across.mean()) if spill.size else math.nan,
                                "mean_spill": float(spill.mean()) if spill.size else math.nan,
                                "max_spill": float(spill.max()) if spill.size else math.nan},
        "homogeneity": build_mod._measures(test, chosen.size),
        "similarity": parts,
        "ratio": [float(ratio.min()), float(np.median(ratio)), float(ratio.max())] if ratio.size else None,
        "effective_sites": effective_sites(maxima[chosen]),
        "years": int(index.size),
        "trend": mann_kendall(regional),
        "parent": parent,
    }
