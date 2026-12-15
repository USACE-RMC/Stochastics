"""The committed tables of the SST rainfall report: exact curves and their diagnostics against the AORC record.

Reads the exact measures of ``measure.py`` and the record's tables and writes, in the study's tables folder, the tables
``stochastics.study.report.nonparametric_sst`` reads. A table a study cannot hold is left out, which drops its section of the report:

``curves.csv``         depth at AEP per variant, storm law and scale: AEP = 1 - exp(-lambda S(x)), the Poisson annual
                       maximum of the exact survival, at the variant's own G6 rate. Exact at the bin edges.
``litmus.csv``         the basin's curve, measured on its own watershed, beside that of the sub-basins' area-weighted mean; drawn, never graded.
``bands.csv``          the 90 % Beta range of the effective record along the full length of each curve (pointwise).
``gof.csv``            KS and Anderson-Darling distance of the record's probability-integral transform under the exact
                       CDF, with p-values against 45-year draws of the SST's own synthetic years, which also carry its
                       dependence between sites; the field test in the table's header.
``null_checks.csv``    the report's graded record checks against draws of the record's years from the SST's own years
                       (``null_checks``): the basin's exceedance-share deviance and every scale's Anderson-Darling distance, by min-p.
``summary.csv``        maximum depths and catalog ceilings per scale.
``tcap.csv``           the point and weighted return-period caps of the basin, gage scales and one cell.
``anchors.csv``        the SST depth against the record's Weibull depth at the anchor AEPs.
``season.csv``         the annual rate of basin storms per month and depth class, SST and observed.
``correlation.csv``,   the intersite correlation of annual maxima and of basin storms deeper than 2 in, per sub-basin
``correlation_fits.csv``  pair with its distance, and the exponential fit rho = c exp(-h / L) of each cloud.
``structure.csv``      the mean sub-basin depth per basin inch, given a basin depth over 2 in.
``lambda_scales.csv``, the G6 rate by scale with its paired bootstrap interval, the storm-count likelihood rate and its
``lambda_anchors.csv`` shape test, and G6's anchors.
``anchor_sets.csv``    the rate and the basin's and sub-basins' percent off the record at the anchor AEPs under each of the study's
                       anchor sets, beside its calibration anchors, read on the same exact curves.
``rate_curves.csv``    storms per year above each depth at the basin and gage scales: lambda S(x) against the record's count.
``arf.csv``            the areal reduction factor at each scale and AEP: the scale's depth over the mean depth of its cells at
                       the same AEP, exact for the SST and from Weibull depths of the record's cell maxima.
``grid_stability.csv`` the odd-even stability and the skill of each AORC grid.
``recipe_rates.csv``,  the G6 rate of each AORC grid and storm law, and its seasonal weights, which ``sst_recipe.resolve`` reads;
``storm_weights_<grid>.csv``, ``recipe.json``: the default recipe and what it resolves to.
``run_settings.csv``   each run's catalog size, placements and calibrated values, the settings panel of the report.
``dispersion.csv``     the dispersion of the observed storm counts against the SST's Poisson years.
``lmoments.csv``       L-moment ratios of the annual maxima and the discordancy measure, record and exact SST.
``timing.csv``         the temporal concentration of storms deeper than 2 in.
``homogeneity.csv``,   the domain's L-moment statistics and Hosking-Wallis H by distance band from the basin, and the
``domain_map.csv``     lattice of cell statistics, when the AORC stack exists.

``bootstrap.py`` writes ``bootstrap.csv``, the curves' limits, and ``atlas14.py`` writes ``atlas14.csv`` and ``arf_fit.csv`` from ``arf.csv``.
"""

from __future__ import annotations

import functools
import itertools
import json
import math

import numpy as np
from pynumerics.distributions import ChiSquared, standard_cdf
from pynumerics.statistics import column_percentiles, pearson
from stochastics.postprocess.uncertainty.beta import annual_beta_limit_aeps

from stochastics.study.sst import FALLBACK_GRID, PREFERRED_GRID, ResolvedRecipe
from stochastics.study.sst_steps import grids as G
from stochastics.study.sst_steps.common import (
    NO_PROGRESS,
    Table,
    separable_least_squares,
    day_of_year,
    num,
    omit,
    poisson_interval,
    read_commented_csv,
    resolved_grid,
    weibull_anchor_depths,
)
from stochastics.study.sst_steps.links import POISSON, AnnualLink, study_link
from stochastics.study.sst_steps.measure import (
    BASIN_GIVEN_IN,
    BIN_IN,
    BINS,
    COUNTED,
    HOURLY_FLAG_IN,
    MONTH_DEPTHS_IN,
    anchor_series,
    load_grid,
    measure_variants,
    scale_table,
    sensitivity_variant,
    survival_at_edges,
)
from stochastics.study.sst_study import (
    BASIN_SCALE,
    CALIBRATION_ANCHORS,
    SUBBASIN_MEAN,
    SstStudy,
)

__all__ = [  # noqa: F822 - AEP_GRID is computed at first use (__getattr__)
    "AEP_GRID", "ANCHOR_AEPS", "MONTE_CARLO_LEVEL", "ARF_AEPS", "BASIN", "COUNT_BINS_IN", "GIVEN_IN", "IntervalBand", "Measure", "NULL_DRAWS", "OverlapCurve",
    "annual_cdf", "band_limits", "band_record", "band_years", "catalog_storm_rate", "rate_band_limits", "basin_area", "curve_aeps", "discordancy", "dispersion_p", "edges", "exact_l_moments", "exponential_fit", "g6_rate", "quantiles_at", "record", "run",
    "link_lines", "monte_carlo_limits", "monte_carlo_quantiles", "monte_carlo_record_inside", "severity", "subbasin_areas", "total_survival", "uniform_distances", "write_anchor_sets", "write_null_checks",
]

SCRIPT = "stochastics.study.sst_steps.tables"

BASIN = BASIN_SCALE

SAMPLE_BOOTSTRAP = 2000
NULL_DRAWS = 2000
"""The defaults of ``sampling.rainfall.rate_resamples`` and ``null_draws``; a run reads its recipe's."""
SIGNIFICANCE = 0.10
ANCHOR_AEPS = (0.5, 0.2, 0.1, 0.04)
ARF_AEPS = (0.5, 0.2, 0.1)
STABILITY_LAW = "seasonal"
GIVEN_IN = 2.0
"""The basin-depth condition of the event structure (an entry of ``rainfall_exact.BASIN_GIVEN_IN``)."""

COUNT_BINS_IN = (2.0, 3.0, 4.0, np.inf)
BANDS_KM = (0.0, 150.0, 300.0, 600.0, 1000.0, np.inf)
"""The distance bands of the domain's homogeneity, from the basin's cell centroid."""

LATTICE_CELLS = 12
"""The spacing of the domain's sites (48 km)."""

SIMULATIONS = 500
"""The default of ``sampling.rainfall.homogeneity_simulations``; a run reads its recipe's."""
QUALITY_ROWS = 8
KM2_PER_MI2 = 2.589988110336
"""Square kilometres per square mile."""

ATLAS_LABEL = "isopercentile"
"""The name a normalized catalog and its tables give the Atlas 14 grid."""

@functools.cache
def _aep_grid() -> tuple[float, ...]:
    """Return the AEPs of the written curves, computed once, at first use, so importing starts no runtime."""
    return tuple(sorted({float(f"{a:.5g}") for a in standard_cdf(-np.arange(-2.4, 3.75, 0.1))}, reverse=True))


def __getattr__(name: str):
    """Return AEP_GRID, the AEPs of the written curves evenly spaced on the normal-probability axis, as a list."""
    if name == "AEP_GRID":
        return list(_aep_grid())
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class Measure:
    """Load one variant's exact measure, with the survivals of its storm laws.

    Parameters
    ----------
    study : SstStudy
        The study; the measure is read from ``<variant>.npz`` in its work folder.
    variant : str
        The measure's name, such as ``source-qc``.
    link : AnnualLink, optional
        The count law's link, which every curve of the measure is read through. Default the Poisson link.
    """

    def __init__(self, study: SstStudy, variant: str, link: AnnualLink = POISSON) -> None:
        with np.load(study.work / f"{variant}.npz") as data:
            self.data = {key: data[key] for key in data.files}
        self.variant = variant
        self.labels = [str(s) for s in self.data["labels"]]
        self.laws = [str(s) for s in self.data["laws"]]
        self.rates = dict(zip(self.laws, self.data["rates"].tolist(), strict=True))
        self.index = {name: i for i, name in enumerate(self.labels)}
        self.link = POISSON if sensitivity_variant(study, variant) else link
        if self.link.coupled and "class_counts" not in self.data:
            raise ValueError(f"Measure {variant}: the water-year-coupled law reads the measure's class split, which this measure lacks; "
                             "rerun the measure step.")

    def link_survival(self, law: str) -> np.ndarray:
        """Return what the link reads of a storm law at every scale: the survival, or under the coupled law its class split.

        Parameters
        ----------
        law : str
            The storm law.

        Returns
        -------
        numpy.ndarray
            ``(scales, edges)``, or ``(scales, edges, classes)`` under the water-year-coupled law, the uncoupled class first.
        """
        if not self.link.coupled:
            return self.survival(law)
        return np.moveaxis(survival_at_edges(self.data["class_counts"][self.law_index(law)]), 0, -1)

    def law_index(self, law: str) -> int:
        """Return a storm law's axis index.

        Parameters
        ----------
        law : str
            The storm law, such as ``exposure`` or ``seasonal``.

        Returns
        -------
        int
            The law's position on the measure's law axis.

        Raises
        ------
        ValueError
            If the measure holds no such law.
        """
        return self.laws.index(law)

    def survival(self, law: str, group: int | None = None) -> np.ndarray:
        """Return the strict survival at the bin edges; a group's is conditional on the group.

        Parameters
        ----------
        law : str
            The storm law.
        group : int, optional
            A group of the measure's counts. Default all groups together.

        Returns
        -------
        numpy.ndarray
            The probability that a (storm, placement) pair's depth exceeds each bin edge, ``(scales, edges)``. A group's
            is normalized by the group's own mass at the first scale.
        """
        counts = self.data["counts"][self.law_index(law)]
        mass = counts.sum(axis=0) if group is None else counts[group] / counts[group][0].sum()
        return survival_at_edges(mass)


def edges() -> np.ndarray:
    """Return the depth at every bin edge.

    Returns
    -------
    numpy.ndarray
        The bin edges, inches, from zero in steps of the measure's bin width.
    """
    return np.arange(BINS) * BIN_IN


def severity(curve: np.ndarray, depths: np.ndarray) -> np.ndarray:
    """Return the survival at depths, linear between the bin edges.

    Parameters
    ----------
    curve : numpy.ndarray
        One scale's survival at the bin edges; or its class split ``(edges, classes)`` under the water-year-coupled law
        (``links.AnnualLink``), each class interpolated alone.
    depths : numpy.ndarray
        The depths, inches.

    Returns
    -------
    numpy.ndarray
        The survival S(x) at each depth; beyond the last edge it holds the last edge's value. A class split gives a last axis of
        its classes.
    """
    if curve.ndim == 2:
        return np.stack([np.interp(depths, edges(), curve[:, c]) for c in range(curve.shape[1])], axis=-1)
    return np.interp(depths, edges(), curve)


def _poisson(link: AnnualLink | None) -> bool:
    """Return whether a link is the Poisson one, which every function reads by its own arithmetic, bit for bit as before count laws."""
    return link is None or link.is_poisson


def total_survival(curve: np.ndarray) -> np.ndarray:
    """Return a scale's survival at the bin edges: the curve itself, or a class split's sum over its classes.

    Parameters
    ----------
    curve : numpy.ndarray
        One scale's survival at the bin edges, or its class split ``(edges, classes)``.

    Returns
    -------
    numpy.ndarray
        The survival at each bin edge.
    """
    return curve.sum(axis=-1) if curve.ndim == 2 else curve


def annual_cdf(curve: np.ndarray, rate: float, depths: np.ndarray, link: AnnualLink | None = None) -> np.ndarray:
    """Return the annual-maximum CDF G(1 - S(x)) at depths: exp(-rate S(x)) under Poisson arrivals.

    Parameters
    ----------
    curve : numpy.ndarray
        One scale's survival at the bin edges (its class split under the water-year-coupled law).
    rate : float
        The storm arrival rate, storms per year.
    depths : numpy.ndarray
        The depths, inches.
    link : AnnualLink, optional
        The count law's link. Default the Poisson link.

    Returns
    -------
    numpy.ndarray
        The probability that the year's maximum is at most each depth.
    """
    if _poisson(link):
        return np.exp(-rate * severity(curve, depths))
    return 1.0 - link.aep(severity(curve, depths), rate)


def curve_aeps(curve: np.ndarray, rate: float, link: AnnualLink | None = None) -> np.ndarray:
    """Return the AEP at every bin edge, 1 - G(1 - S(x)): 1 - exp(-rate S(x)) under Poisson arrivals.

    Parameters
    ----------
    curve : numpy.ndarray
        One scale's survival at the bin edges (its class split under the water-year-coupled law).
    rate : float
        The storm arrival rate, storms per year.
    link : AnnualLink, optional
        The count law's link. Default the Poisson link.

    Returns
    -------
    numpy.ndarray
        The annual exceedance probability at each bin edge.
    """
    if _poisson(link):
        return -np.expm1(-rate * curve)
    return link.aep(curve, rate)


def quantiles_at(curve: np.ndarray, rate: float, aeps: np.ndarray, link: AnnualLink | None = None) -> np.ndarray:
    """Return the depth at AEPs: the first bin edge whose AEP is at most each; NaN beyond the catalog's top.

    Parameters
    ----------
    curve : numpy.ndarray
        One scale's survival at the bin edges (its class split under the water-year-coupled law).
    rate : float
        The storm arrival rate, storms per year.
    aeps : numpy.ndarray
        The annual exceedance probabilities.
    link : AnnualLink, optional
        The count law's link, through which the AEP of each bin edge is read. Default the Poisson link.

    Returns
    -------
    numpy.ndarray
        The depth at each AEP, inches; NaN where the AEP is below the curve's smallest positive AEP, and everywhere on a curve
        no placement wets (no positive AEP).
    """
    aep = curve_aeps(curve, rate, link)
    position = np.searchsorted(-aep, -np.asarray(aeps), side="left")
    out = position.astype(float) * BIN_IN
    positive = aep[aep > 0]
    floor = positive.min() if positive.size else np.inf
    out[(position >= aep.size) | (np.asarray(aeps) < floor)] = np.nan
    return out


def g6_rate(curve: np.ndarray, anchor_depths: np.ndarray, anchors: np.ndarray, link: AnnualLink | None = None) -> np.ndarray:
    """Return the anchor rates on a scale's survival: -ln(1 - 1/T) / S(Q_T) under Poisson arrivals.

    Under another count law each anchor's rate is the mean count at which the law's annual link puts Q_T at AEP 1 / T, the
    family's shape kept (``links.AnnualLink.anchor_rate``, ``anchor_mean`` of ``stochastics.transposition.arrivals``).

    Parameters
    ----------
    curve : numpy.ndarray
        One scale's survival at the bin edges (its class split under the water-year-coupled law).
    anchor_depths : numpy.ndarray
        The record's depth Q_T at each anchor, inches.
    anchors : numpy.ndarray
        The anchor return periods T, years.
    link : AnnualLink, optional
        The count law's link. Default the Poisson link.

    Returns
    -------
    numpy.ndarray
        The arrival rate, storms per year, that puts each anchor depth at its return period; inf where the law cannot reach it.
    """
    if _poisson(link):
        return -np.log1p(-1.0 / anchors) / severity(curve, anchor_depths)
    at = severity(curve, np.asarray(anchor_depths, dtype=float))
    return np.array([link.anchor_rate(float(t), s) for t, s in zip(np.asarray(anchors, dtype=float), at, strict=True)])


def uniform_distances(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the KS and Anderson-Darling distances of samples ``(..., n)`` from the uniform law.

    Parameters
    ----------
    u : numpy.ndarray
        Samples on (0, 1) along the last axis; values are clipped 1e-12 inside the ends.

    Returns
    -------
    ks : numpy.ndarray
        The Kolmogorov-Smirnov distance of each sample.
    ad : numpy.ndarray
        The Anderson-Darling statistic of each sample.
    """
    ordered = np.clip(np.sort(u, axis=-1), 1e-12, 1.0 - 1e-12)
    n = ordered.shape[-1]
    i = np.arange(1, n + 1)
    ks = np.maximum((i / n - ordered).max(axis=-1), (ordered - (i - 1) / n).max(axis=-1))
    ad = -n - np.mean((2 * i - 1) * (np.log(ordered) + np.log1p(-ordered[..., ::-1])), axis=-1)
    return ks, ad


def exact_l_moments(curve: np.ndarray, rate: float, link: AnnualLink | None = None) -> np.ndarray:
    """Return (l1, l2, t3, t4) of the annual maximum from the exact CDF, by probability-weighted moments on the bins.

    Parameters
    ----------
    curve : numpy.ndarray
        One scale's survival at the bin edges (its class split under the water-year-coupled law).
    rate : float
        The storm arrival rate, storms per year.
    link : AnnualLink, optional
        The count law's link. Default the Poisson link.

    Returns
    -------
    numpy.ndarray
        The mean l1 and L-scale l2 (inches) and the L-skewness t3 and L-kurtosis t4, each bin's mass at its midpoint.
    """
    cdf = np.exp(-rate * curve) if _poisson(link) else 1.0 - link.aep(curve, rate)
    middle = edges()[:-1] + BIN_IN / 2.0
    d = np.diff(cdf)
    u = 0.5 * (cdf[1:] + cdf[:-1])
    b = [float(np.sum(middle * u ** r * d)) for r in range(4)]
    l1, l2, l3, l4 = b[0], 2 * b[1] - b[0], 6 * b[2] - 6 * b[1] + b[0], 20 * b[3] - 30 * b[2] + 12 * b[1] - b[0]
    return np.array([l1, l2, l3 / l2, l4 / l2])


def discordancy(ratios: np.ndarray) -> np.ndarray:
    """Return the Hosking-Wallis discordancy of ``(sites, 3)`` (L-CV, t3, t4).

    ``pynumerics.regional.RegionalData.discordancy`` agrees to 2.3e-15 relative; this vectorized form stays beside
    the homogeneity simulation, whose random stream differs from ``RegionalHomogeneityTest``.

    Parameters
    ----------
    ratios : numpy.ndarray
        Each site's L-CV, L-skewness and L-kurtosis, ``(sites, 3)``.

    Returns
    -------
    numpy.ndarray
        Each site's discordancy D, with a pseudo-inverse of the sites' scatter matrix.
    """
    ratios = np.asarray(ratios, dtype=float)
    centred = ratios - ratios.mean(axis=0)
    n = ratios.shape[0]
    inverse = np.linalg.pinv(centred.T @ centred)
    return n / 3.0 * np.einsum("ij,jk,ik->i", centred, inverse, centred)


def exponential_fit(distance: np.ndarray, rho: np.ndarray) -> tuple[float, float, float]:
    """Return (c, L, rmse) of the least-squares fit rho = c exp(-h / L).

    Parameters
    ----------
    distance : numpy.ndarray
        The pair distances h, km.
    rho : numpy.ndarray
        The pair correlations.

    Returns
    -------
    c : float
        The fitted correlation at zero distance, in [0, 1].
    length : float
        The fitted decay length L, km, in [1, 1e5].
    rmse : float
        The root-mean-square residual of the fit.
    """
    distance, rho = np.asarray(distance, dtype=float), np.asarray(rho, dtype=float)
    (c,), length = separable_least_squares(lambda L: np.exp(-distance / L)[:, None], rho, (0.0,), (1.0,), 1.0, 1e5, 200.0)
    return float(c), float(length), float(np.sqrt(np.mean((c * np.exp(-distance / length) - rho) ** 2)))


def record(study: SstStudy):
    """Return the record tables: sub-basin and scale AMS (name to years-order depths), years and the storm matrix.

    Parameters
    ----------
    study : SstStudy
        The study; reads ``por_ams.csv`` and ``por_storms.csv`` among its tables.

    Returns
    -------
    series : dict of str to numpy.ndarray
        Each sub-basin's and scale's annual maxima, inches, in year order.
    years : list of int
        The record's years.
    storms : dict of str to dict
        Each basin storm, keyed by its first step's end (UTC text), to each scale's depth, inches.
    """
    ams: dict[str, dict[int, float]] = {}
    for row in read_commented_csv(study.tables / "por_ams.csv"):
        ams.setdefault(row["scale"], {})[int(row["year"])] = float(row["ams_in"])
    years = sorted(next(iter(ams.values())))
    series = {name: np.array([by_year[y] for y in years]) for name, by_year in ams.items()}
    storms: dict[str, dict[str, float]] = {}
    for row in read_commented_csv(study.tables / "por_storms.csv"):
        storms.setdefault(row["first_step_end_utc"], {})[row["scale"]] = float(row["depth_in"])
    return series, years, storms


def band_limits(curve: np.ndarray, rate: float, aeps: np.ndarray, years: int, link: AnnualLink | None = None,
                level: float = 0.90) -> tuple[np.ndarray, np.ndarray]:
    """Return the 90 % depth range of a record of the given years at AEPs along a curve.

    At AEP p the non-exceedance probability of the order statistic at that position is Beta((years + 1)(1 - p),
    (years + 1) p); at a Weibull position this is the order statistic's exact law. Its quantiles are Stochastics' one
    annual-scale Beta (``stochastics.postprocess.uncertainty.beta.annual_beta_limit_aeps``, each limit's AEP on the small side of the law). Its 5 and 95 % points are read back
    through the curve, and a limit past the curve's end stops at the catalog's deepest pair. A curve no placement wets reads
    zero at both limits. The range is in AEP, so a count law changes only the read-back, through its link.

    Parameters
    ----------
    curve : numpy.ndarray
        One scale's survival at the bin edges (its class split under the water-year-coupled law).
    rate : float
        The storm arrival rate, storms per year.
    aeps : numpy.ndarray
        The annual exceedance probabilities.
    years : int
        The record length n, years.
    link : AnnualLink, optional
        The count law's link. Default the Poisson link.
    level : float, optional
        The two-sided level. Default 0.90, the 5 and 95 % points.

    Returns
    -------
    lower : numpy.ndarray
        The lower depth limit at each AEP, inches.
    upper : numpy.ndarray
        The upper depth limit at each AEP, inches.
    """
    wet = np.nonzero(total_survival(curve) > 0.0)[0]
    if wet.size == 0:
        return np.zeros(aeps.shape), np.zeros(aeps.shape)
    top = float(wet.max() * BIN_IN)
    tail = (1.0 - level) / 2.0
    points = (0.05, 0.95) if level == 0.90 else (tail, 1.0 - tail)
    limits = []
    for f in points:
        # Each limit's AEP on the small side of the law: 1 - u cancels to 0 in the far tail (u near 1).
        at = np.asarray(annual_beta_limit_aeps(1.0 - f, aeps, years), dtype=np.float64)
        depth = np.nan_to_num(quantiles_at(curve, rate, at, link), nan=top)  # beyond the curve's reach: its top
        limits.append(np.where(np.isnan(at), np.nan, depth))  # a limit the law cannot resolve stays missing
    return limits[0], limits[1]


def rate_band_limits(curve: np.ndarray, rate: float, aeps: np.ndarray, years: float, rate_c: float, link: AnnualLink | None = None,
                     factors: np.ndarray | None = None, level: float = 0.90) -> tuple[np.ndarray, np.ndarray]:
    """Return the storm-count rate interval's depth range at AEPs along a curve.

    At AEP p the curve's rate Lambda_p = -ln(1 - p) is read as Gamma((n_p + 1) Lambda_p / c, rate (n_p + 1) / c), n_p the record
    times the AEP's overlap factor (``stochastics.postprocess.uncertainty.rate``). Its two-sided ``level`` points give the limits'
    AEPs, 1 - exp(-Lambda), read back through the curve as the Beta band's are (a limit past the curve's end stops at the catalog's
    deepest pair; a curve no placement wets reads zero).

    Parameters
    ----------
    curve : numpy.ndarray
        One scale's survival at the bin edges.
    rate : float
        The storm arrival rate, storms per year.
    aeps : numpy.ndarray
        The annual exceedance probabilities.
    years : float
        The record length n, years.
    rate_c : float
        The storm-rate factor c.
    link : AnnualLink, optional
        The count law's link. Default the Poisson link.
    factors : numpy.ndarray, optional
        Each AEP's overlap factor kappa_bar / kappa; default 1.
    level : float, optional
        The two-sided level. Default 0.90.

    Returns
    -------
    lower : numpy.ndarray
        The lower depth limit at each AEP, inches.
    upper : numpy.ndarray
        The upper depth limit at each AEP, inches.
    """
    from stochastics.postprocess.uncertainty.rate import storm_rate_aep_quantiles

    aeps = np.asarray(aeps, dtype=np.float64)
    wet = np.nonzero(total_survival(curve) > 0.0)[0]
    if wet.size == 0:
        return np.zeros(aeps.shape), np.zeros(aeps.shape)
    top = float(wet.max() * BIN_IN)
    records = float(years) * (np.ones(aeps.shape) if factors is None else np.asarray(factors, dtype=np.float64))
    tail = (1.0 - level) / 2.0
    common = np.asarray(storm_rate_aep_quantiles(1.0 - tail, aeps, records, rate_c), dtype=np.float64)
    rare = np.asarray(storm_rate_aep_quantiles(tail, aeps, records, rate_c), dtype=np.float64)
    lower, upper = (quantiles_at(curve, rate, at, link) for at in (common, rare))
    return np.nan_to_num(lower, nan=top), np.nan_to_num(upper, nan=top)


class OverlapCurve:
    """The overlap curve of ``overlap.csv``: kappa and kappa_bar by storm law and scale, read at any AEP.

    Parameters
    ----------
    study : SstStudy
        The study; ``overlap.csv`` among its tables (the ``erl`` step's).
    tail : str
        ``hold``, kappa outside the graded AEPs held at the nearer graded end, or ``read``, as the catalog reads it.
    """

    def __init__(self, study: SstStudy, tail: str) -> None:
        from stochastics.uncertainty.erl import GRADED_AEPS

        self.tail = tail
        self.ends = (min(GRADED_AEPS), max(GRADED_AEPS))
        rows = read_commented_csv(study.tables / "overlap.csv")
        self.rows: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, float]] = {}
        grouped: dict[tuple[str, str], list[dict]] = {}
        for row in rows:
            grouped.setdefault((row["law"], row["scale"]), []).append(row)
        for key, found in grouped.items():
            kept = [r for r in found if r["kappa"] and r["kappa_bar"]]
            if not kept:
                continue
            aeps = np.array([float(r["aep"]) for r in kept])
            order = np.argsort(_overlap_axis(aeps))
            self.rows[key] = (aeps[order], np.array([float(r["kappa"]) for r in kept])[order], float(kept[0]["kappa_bar"]))

    def factors(self, law: str, scale: str, aeps: np.ndarray) -> np.ndarray:
        """Return kappa_bar / kappa at each AEP; 1 where the table holds no overlap curve for the law and scale.

        Parameters
        ----------
        law : str
            The storm law.
        scale : str
            The scale.
        aeps : numpy.ndarray
            The AEPs.

        Returns
        -------
        numpy.ndarray
            The factors, interpolated in ln(-ln(1 - AEP)) between the table's AEPs and held flat past its ends.
        """
        aeps = np.asarray(aeps, dtype=np.float64)
        found = self.rows.get((law, scale))
        if found is None:
            return np.ones(aeps.shape)
        at = np.clip(aeps, *self.ends) if self.tail == "hold" else aeps
        known, kappa, kappa_bar = found
        return kappa_bar / np.interp(_overlap_axis(at), _overlap_axis(known), kappa)


def _overlap_axis(aeps: np.ndarray) -> np.ndarray:
    """Return ln(-ln(1 - AEP)), the axis the overlap curve is interpolated on (ascending with the AEP)."""
    with np.errstate(divide="ignore"):
        return np.log(-np.log1p(-np.clip(np.asarray(aeps, dtype=np.float64), 1e-300, 1.0 - 1e-16)))


class IntervalBand:
    """The interval of a study's curves at its record length: ``storm-rate`` or ``annual-beta`` (``uncertainty.method``).

    Parameters
    ----------
    study : SstStudy
        The study.
    record_years : int
        The record's years, read when no record length is stated or computed.
    storm_rate : float, optional
        The catalog's storms a year (the sum of its storms' exposure rates); the storm-rate interval's c is each curve's rate over
        it unless ``uncertainty.rate_c`` states c. Required for a computed c.

    Raises
    ------
    ValueError
        If the storm-rate interval is asked of the water-year-coupled count law, or a computed c lacks the catalog's storm rate.
    """

    def __init__(self, study: SstStudy, record_years: int, storm_rate: float | None = None) -> None:
        settings = study.recipe.uncertainty
        self.interval = settings.interval
        self.level = settings.level_value
        self.years = band_years(study, record_years)
        self.record = band_record(study, record_years) if self.interval == "storm-rate" else float(self.years)
        self.c_stated = None if settings.rate_c_policy == "computed" else float(settings.rate_c_policy)
        self.storm_rate = storm_rate
        self.overlap = None
        self.tail = settings.overlap_tail_policy
        if self.interval == "storm-rate":
            if study_link(study).coupled:
                raise ValueError("The storm-rate interval reads the curve's storm rate, which the water-year-coupled count law does not hold apart "
                                 "from its classes; choose uncertainty.method annual-beta or bootstrap for this study.")
            if self.c_stated is None and not (storm_rate and storm_rate > 0.0):
                raise ValueError("The storm-rate interval's computed c needs the catalog's storm rate.")
            if settings.overlap_policy and (study.tables / "overlap.csv").exists():
                self.overlap = OverlapCurve(study, self.tail)
            elif settings.overlap_policy:
                raise ValueError("The storm-rate interval reads the overlap curve, overlap.csv, which the erl step writes; run it, or set "
                                 "uncertainty.overlap false.")

    def c(self, rate: float) -> float:
        """Return c for a curve of this rate: the stated c, or the rate over the catalog's storm rate.

        Parameters
        ----------
        rate : float
            The curve's rate, storms a year.

        Returns
        -------
        float
            The storm-rate factor c.
        """
        return self.c_stated if self.c_stated is not None else float(rate) / float(self.storm_rate)

    def limits(self, law: str, scale: str, curve: np.ndarray, rate: float, aeps: np.ndarray, link: AnnualLink | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return the depth limits at AEPs along one curve.

        Parameters
        ----------
        law : str
            The storm law.
        scale : str
            The scale.
        curve : numpy.ndarray
            The scale's survival at the bin edges.
        rate : float
            The curve's rate.
        aeps : numpy.ndarray
            The AEPs.
        link : AnnualLink, optional
            The count law's link.

        Returns
        -------
        tuple of numpy.ndarray
            The lower and upper limits, inches.
        """
        if self.interval == "annual-beta":
            return band_limits(curve, rate, aeps, self.years, link, self.level)
        factors = None if self.overlap is None else self.overlap.factors(law, scale, aeps)
        return rate_band_limits(curve, rate, aeps, self.record, self.c(rate), link, factors, self.level)

    def header_line(self, study: SstStudy) -> str:
        """Return the band's header line for ``bands.csv``.

        Parameters
        ----------
        study : SstStudy
            The study.

        Returns
        -------
        str
            The line.
        """
        source = "erl.csv" if study.recipe.erl == "computed" else "the recipe"
        tail = (1.0 - self.level) / 2.0
        points = f"{100.0 * tail:g} and {100.0 * (1.0 - tail):g} %"
        if self.interval == "annual-beta":
            return (f"band: pointwise {points} points of Beta((n + 1)(1 - aep), (n + 1) aep), n = {self.years}, the effective record length of "
                    f"{source}, read back through the curve as depth; every AEP the curve reaches; a limit past the curve's end stops at the "
                    "catalog's deepest pair; a limit the Beta law cannot resolve at this n is left blank "
                    "(stochastics.postprocess.uncertainty.beta.annual_beta_limit_aeps)")
        c = (f"c = {self.c_stated:g}, stated" if self.c_stated is not None
             else f"c = rate / {self.storm_rate:.6g} (the curve's rate over the catalog's storms a year)")
        overlap = ("n_p = n kappa_bar / kappa(p), the overlap curve of overlap.csv (read on the study's own measure and applied by storm law, "
                   "scale and AEP to every variant), " + ("held at its graded ends outside AEP 0.95 to 0.05"
                   if self.tail == "hold" else "read on the catalog at every AEP")) if self.overlap is not None else "no overlap curve (n_p = n)"
        return (f"band: pointwise {points} points of the storm-count rate interval, Lambda ~ Gamma((n_p + 1) Lambda_p / c, rate (n_p + 1) / c), "
                f"Lambda_p = -ln(1 - aep), n = {self.record:g}, the effective record length of {source}; {c}; {overlap}; read back through the "
                "curve as depth; graded on AEP 0.95 to 0.05 only; a limit past the curve's end stops at the catalog's deepest pair")


def band_record(study: SstStudy, record_years: int) -> float:
    """Return the storm-rate interval's n: the recipe's stated number, ``erl.csv``'s ``erl_years`` unrounded, or the record's years.

    Parameters
    ----------
    study : SstStudy
        The study.
    record_years : int
        The record's years, used when ``erl.csv`` is missing or holds no finite ``erl_years``.

    Returns
    -------
    float
        The record length, years.
    """
    if study.recipe.erl != "computed":
        return float(study.recipe.erl)
    path = study.tables / "erl.csv"
    rows = read_commented_csv(path) if path.exists() else []
    try:
        value = float(rows[0].get("erl_years") or "nan") if rows else math.nan
    except ValueError:
        value = math.nan
    return value if math.isfinite(value) else float(record_years)


def catalog_storm_rate(study: SstStudy) -> float:
    """Return the catalog's storms a year: the sum of its storms' exposure rates, one over each storm's exposure years.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    float
        Storms a year.
    """
    header, _ = load_grid(study)
    return float(sum(1.0 / s.exposure_years for s in header.storms))


def band_years(study: SstStudy, record_years: int) -> int:
    """Return the n of the 90 % range: the recipe's stated number, the effective record length of ``erl.csv``, or the record's years without one.

    Parameters
    ----------
    study : SstStudy
        The study; a recipe whose ``erl`` is ``computed`` reads ``erl.csv`` among its tables.
    record_years : int
        The record's years, used when ``erl.csv`` is missing or holds no finite ``erl_years``.

    Returns
    -------
    int
        The record length, years, rounded to a whole number.
    """
    if study.recipe.erl != "computed":
        return round(float(study.recipe.erl))
    path = study.tables / "erl.csv"
    rows = read_commented_csv(path) if path.exists() else []
    try:
        value = float(rows[0].get("erl_years") or "nan") if rows else math.nan
    except ValueError:
        value = math.nan
    return round(value) if math.isfinite(value) else record_years


MONTE_CARLO_LEVEL = 0.90
"""The level of a naive Monte Carlo run's band: the order-statistic range of each empirical quantile."""


def monte_carlo_quantiles(sample: np.ndarray, aeps: np.ndarray) -> np.ndarray:
    """Return the empirical depth at each AEP of a naive Monte Carlo run's simulated annual maxima, at Weibull plotting positions.

    The depth at AEP ``a`` is the order statistic at position ``(1 - a)(n + 1)`` of the ``n`` simulated years, linear between
    neighbours; an AEP the years do not reach (a position under 1 or over ``n``) has none (NaN).

    Parameters
    ----------
    sample : numpy.ndarray
        The simulated annual maxima at one scale, one per year.
    aeps : numpy.ndarray
        The AEPs.

    Returns
    -------
    numpy.ndarray
        The depths, NaN where the years do not reach.
    """
    ordered = np.sort(np.asarray(sample, dtype=float))
    n = ordered.size
    position = (1.0 - np.asarray(aeps, dtype=float)) * (n + 1)
    out = np.full(position.shape, np.nan)
    held = (position >= 1.0) & (position <= n)
    out[held] = np.interp(position[held], np.arange(1, n + 1), ordered)
    return out


def monte_carlo_limits(sample: np.ndarray, aeps: np.ndarray, level: float = MONTE_CARLO_LEVEL) -> tuple[np.ndarray, np.ndarray]:
    """Return the distribution-free range of each empirical quantile of a naive Monte Carlo run: the sampling noise of its curve.

    The number of simulated years below the true quantile at non-exceedance ``F`` is binomial(``n``, ``F``), so the order statistics
    at ``nF -/+ z sqrt(nF(1 - F))`` (the normal approximation, ``z`` the two-sided ``level`` point) bracket it with about that
    probability. Ranks are clipped to the sample; an AEP the years do not reach has none (NaN).

    Parameters
    ----------
    sample : numpy.ndarray
        The simulated annual maxima at one scale, one per year.
    aeps : numpy.ndarray
        The AEPs.
    level : float, default ``MONTE_CARLO_LEVEL``
        The two-sided level.

    Returns
    -------
    tuple of numpy.ndarray
        The lower and upper depths.
    """
    from statistics import NormalDist

    ordered = np.sort(np.asarray(sample, dtype=float))
    n = ordered.size
    f = 1.0 - np.asarray(aeps, dtype=float)
    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    spread = z * np.sqrt(n * f * (1.0 - f))
    held = ((1.0 - f) * (n + 1) >= 1.0) & (f * (n + 1) >= 1.0)
    low_rank = np.clip(np.floor(n * f - spread), 1, n).astype(int)
    high_rank = np.clip(np.ceil(n * f + spread), 1, n).astype(int)
    lower, upper = ordered[low_rank - 1], ordered[high_rank - 1]
    return np.where(held, lower, np.nan), np.where(held, upper, np.nan)


def monte_carlo_record_inside(sample: np.ndarray, ams: np.ndarray, level: float = MONTE_CARLO_LEVEL) -> np.ndarray:
    """Return whether each of a record's annual maxima lies inside a naive Monte Carlo run's range at its own Weibull AEP.

    Parameters
    ----------
    sample : numpy.ndarray
        The simulated annual maxima at one scale, one per year.
    ams : numpy.ndarray
        The record's annual maxima, ascending.
    level : float, default ``MONTE_CARLO_LEVEL``
        The two-sided level.

    Returns
    -------
    numpy.ndarray of bool
        One per record year: the order statistic of rank ``i`` (ascending) at AEP ``1 - i / (n + 1)``.
    """
    n = len(ams)
    position = 1.0 - np.arange(1, n + 1) / (n + 1)
    lower, upper = monte_carlo_limits(sample, position, level)
    return (ams >= lower) & (ams <= upper)


def _monte_carlo(study: SstStudy) -> bool:
    """Return True when the study's curves come from its simulated years (``sampling.design`` ``monte-carlo``), not the exact measure."""
    return study.recipe.sampling.design == "monte-carlo"


def write_bands(study: SstStudy, measures: dict[str, Measure], band: IntervalBand, series: dict, limits=None) -> None:
    """Write the interval along each curve's full length at the study's record length, or the run's catalog limits.

    The interval is ``band``'s (``uncertainty.method`` ``storm-rate`` or ``annual-beta``). With ``limits``
    (``sst_steps.limits.CatalogLimits``, under ``bootstrap`` or ``jackknife``) the rows are the estimator's limits at the same AEPs,
    named in the header with their policies, for every storm law; a scale without them has no rows.
    """
    interval = band
    if _monte_carlo(study):
        band = (f"band: the {MONTE_CARLO_LEVEL:.0%} order-statistic range of each empirical quantile of the run's "
                f"{study.recipe.sampling.rainfall.years:,} simulated years (naive Monte Carlo)")
    elif limits is None:
        band = interval.header_line(study)
    else:
        band = f"band: {limits.header_line}; every AEP the curve reaches"
    table = Table("bands.csv", ["variant", "law", "scale", "aep", "lower_in", "upper_in"], [f"generator: {SCRIPT}", band] + link_lines(measures))
    grid = np.array(_aep_grid())
    for variant, m in measures.items():
        for law in m.laws:
            curve = m.link_survival(law)
            for k, name in enumerate(m.labels):
                if name not in series:
                    continue
                if _monte_carlo(study):
                    lower, upper = monte_carlo_limits(m.data[f"year_max_{law}"][:, k], grid)
                    held = np.isfinite(lower) & np.isfinite(upper)
                    lower, upper = lower[held], upper[held]
                    for a, low, high in zip(grid[held], lower, upper, strict=True):
                        table.add(variant=variant, law=law, scale=name, aep=num(float(a)), lower_in=num(round(float(low), 3)), upper_in=num(round(float(high), 3)))
                    continue
                held = np.isfinite(quantiles_at(curve[k], m.rates[law], grid, m.link))
                if limits is None:
                    lower, upper = interval.limits(law, name, curve[k], m.rates[law], grid[held], m.link)
                else:
                    found = limits.limits(variant, law, name, grid[held])
                    if found is None:
                        continue
                    lower, upper = found
                for a, low, high in zip(grid[held], lower, upper, strict=True):
                    table.add(variant=variant, law=law, scale=name, aep=num(float(a)), lower_in=num(round(float(low), 3)), upper_in=num(round(float(high), 3)))
    table.write(study.tables)


def write_litmus(study: SstStudy, measures: dict[str, Measure]) -> None:
    """Write ``litmus.csv``: the SST curve of the basin, measured on its own watershed, beside that of the sub-basins' area-weighted mean.

    A study with no sub-basins, or a measure without the litmus scale, writes none.
    """
    if not (study.tables / "por_litmus.csv").exists() or any(SUBBASIN_MEAN not in m.index for m in measures.values()):
        omit(study.tables, "litmus.csv")
        return
    grid = np.array(_aep_grid())
    table = Table("litmus.csv", ["variant", "law", "scale", "aep", "depth_in"], [
        f"generator: {SCRIPT}", (f"curve: as curves.csv, of the basin on its own watershed and of {SUBBASIN_MEAN}, the sub-basins' depths "
        "weighted by mask area at each pair; a litmus beside the basin, which every check reads")])
    for variant, m in measures.items():
        for law in m.laws:
            curve = m.link_survival(law)
            for name in (BASIN_SCALE, SUBBASIN_MEAN):
                for a, d in zip(grid, quantiles_at(curve[m.index[name]], m.rates[law], grid, m.link), strict=True):
                    if np.isfinite(d):
                        table.add(variant=variant, law=law, scale=name, aep=num(float(a)), depth_in=num(round(float(d), 3)))
    table.write(study.tables)


def link_lines(measures: dict[str, Measure]) -> list[str]:
    """Return the header line that names the count law a table's curves are read through; none under Poisson arrivals.

    Parameters
    ----------
    measures : dict of str to Measure
        The exact measures by variant.

    Returns
    -------
    list of str
        One line, ``count law: ...``, when a measure reads a law other than Poisson; otherwise empty, so a Poisson table keeps its bytes.
    """
    links = {m.link.family: m.link for m in measures.values() if not m.link.is_poisson}
    if not links:
        return []
    family, link = next(iter(links.items()))
    poisson = [v for v, m in measures.items() if m.link.is_poisson]
    split = (f" on each pair's basin depth class (boundaries {', '.join(f'{b:g}' for b in link.boundaries)} in), split at every scale"
             if link.coupled else "")
    return [(f"count law: AEP = 1 - G(1 - S(x)), G the {family} law of the record's basin storms (resolve_arrivals){split}; "
             f"lambda its mean{'; Poisson for ' + ', '.join(poisson) if poisson else ''}")]


def subbasin_labels(study: SstStudy, labels: list[str], series: dict) -> list[str]:
    """Return the sub-basins of a measure that hold a record, in its order; a study's ``Whole basin`` mask holds none."""
    _, members = scale_table(study)
    return [name for name in labels if name not in members and name in series]


def write_curves(study: SstStudy, measures: dict[str, Measure], series: dict, years: list[int], limits=None) -> dict:
    """Write the curves, bands, group curves, anchors and goodness of fit; return the fit results.

    ``limits`` (``sst_steps.limits.CatalogLimits``) replaces the interval (storm-rate or annual-beta) with the run's catalog limits, in ``bands.csv``
    and in each scale's ``inside_band`` share, which is blank for a curve without them.
    """
    grid = np.array(_aep_grid())
    mc = _monte_carlo(study)
    curve_line = (f"curve: naive Monte Carlo, the Weibull quantiles of the annual maxima of {study.recipe.sampling.rainfall.years:,} simulated "
                  "Poisson years (sampling.design monte-carlo); no AEP rarer than the years reach" if mc else
                  ("curve: AEP = 1 - exp(-lambda S(x)), S the exact survival of the (storm, placement) "
                   "pairs at the scale, by FFT correlation (rainfall_exact.py); first bin edge at or below the AEP, bin "
                   f"{BIN_IN} in; lambda the variant's own G6 rate; ends at the catalog's deepest pair"))
    header = [f"generator: {SCRIPT}", curve_line] + link_lines(measures)
    curves = Table("curves.csv", ["variant", "law", "scale", "aep", "depth_in"], header)
    anchors = Table("anchors.csv", ["variant", "law", "scale", "aep", "sst_in", "por_in", "ratio"], header + [
        "por: the record's Weibull depth (preprocess.weibull_anchor_depths) at the AEP"])
    sampled = study.recipe.sampling.rainfall
    null_draws = sampled.null_draws
    gof = Table("gof.csv", ["variant", "law", "scale", "ks", "ks_p", "ad", "ad_p", "inside_band"], header + [
        (f"gof: KS and Anderson-Darling distance of F(record), against {null_draws} draws of {len(years)} of the SST's synthetic "
        f"years (the same {len(years)} years across every scale); inside_band: the share of the record's order statistics inside "
        "bands.csv")] + ([limits.header_line] if limits is not None else []))
    n = len(years)
    rank = np.arange(1, n + 1)
    position = 1.0 - rank / (n + 1)
    interval = IntervalBand(study, n, catalog_storm_rate(study))
    rng = np.random.default_rng(sampled.seed)
    field = {}
    for variant, m in measures.items():
        count = m.data["counts"].shape[-1]
        assert count == BINS + 1
        names = m.labels
        for law in m.laws:
            rate, link = m.rates[law], m.link
            curve = m.link_survival(law)
            year_max = m.data[f"year_max_{law}"]
            draws = rng.integers(0, year_max.shape[0], size=(null_draws, n))
            null_ks, null_ad = np.zeros((null_draws, len(names))), np.zeros((null_draws, len(names)))
            for k, name in enumerate(names):
                if name not in series:
                    continue
                u = annual_cdf(curve[k], rate, year_max[:, k].astype(float), link)
                null_ks[:, k], null_ad[:, k] = uniform_distances(u[draws])
            site_p = np.zeros(len(names))
            for k, name in enumerate(names):
                if name not in series:
                    continue
                depths = monte_carlo_quantiles(year_max[:, k], grid) if mc else quantiles_at(curve[k], rate, grid, link)
                for a, d in zip(grid, depths, strict=True):
                    if np.isfinite(d):
                        curves.add(variant=variant, law=law, scale=name, aep=num(float(a)), depth_in=num(round(float(d), 3)))
                ams = np.sort(series[name])
                if mc:
                    inside = monte_carlo_record_inside(year_max[:, k], ams)
                else:
                    found = interval.limits(law, name, curve[k], rate, position, link) if limits is None else limits.limits(variant, law, name, position)
                    inside = np.array([np.nan]) if found is None else (ams >= found[0]) & (ams <= found[1])
                ks, ad = uniform_distances(annual_cdf(curve[k], rate, ams, link))
                ks_p, ad_p = float(np.mean(null_ks[:, k] >= ks)), float(np.mean(null_ad[:, k] >= ad))
                site_p[k] = ad_p
                gof.add(variant=variant, law=law, scale=name, ks=num(round(float(ks), 4)), ks_p=num(ks_p),
                        ad=num(round(float(ad), 3)), ad_p=num(ad_p), inside_band=num(round(float(inside.mean()), 3)) if inside.dtype == bool else "")
                at = np.array(ANCHOR_AEPS)
                sst = monte_carlo_quantiles(year_max[:, k], at) if mc else quantiles_at(curve[k], rate, at, link)
                por = weibull_anchor_depths(series[name], 1.0 / at)
                for a, s_value, p_value in zip(at, sst, por, strict=True):
                    anchors.add(variant=variant, law=law, scale=name, aep=num(float(a)), sst_in=num(round(float(s_value), 3)),
                                por_in=num(round(float(p_value), 3)), ratio=num(round(float(s_value / p_value), 4)))
            sites = [m.index[name] for name in subbasin_labels(study, names, series)]
            if not sites:
                continue
            null_p = (np.argsort(np.argsort(-null_ad[:, sites], axis=0), axis=0) + 1.0) / null_draws
            null_count = (null_p < SIGNIFICANCE).sum(axis=1)
            observed = int((site_p[sites] < SIGNIFICANCE).sum())
            field[f"{variant}/{law}"] = {"sites_below": observed, "sites": len(sites),
                                         "field_p": float(np.mean(null_count >= observed)),
                                         "null_median": float(np.median(null_count))}
    gof.header.append("field: " + json.dumps(field, sort_keys=True))
    for table in (curves, anchors, gof):
        table.write(study.tables)
    write_bands(study, measures, interval, series, limits)
    return field


def write_null_checks(study: SstStudy, measures: dict[str, Measure], series: dict, years: list[int]) -> None:
    """Write ``null_checks.csv``: the report's graded checks read against draws of the record's years from the SST's own years.

    Parameters
    ----------
    study : SstStudy
        The study.
    measures : dict
        The measures, by variant.
    series : dict
        Each scale's record annual maxima, in year order.
    years : list of int
        The record's years.
    """
    from stochastics.study.sst_steps import null_checks as nulls

    sampled = study.recipe.sampling.rainfall
    n = len(years)
    table = Table("null_checks.csv", ["variant", "law", "check", "scale", "observed", "null_p05", "null_p50", "null_p95", "p", "p_family"], [
        f"generator: {SCRIPT}",
        (f"null: {sampled.null_draws} draws of {n} of the SST's simulated years (the same years at every scale and check), seed stream "
         f"[{sampled.seed}, {nulls.NULL_STREAM}]; p: the share of draws at least as extreme; p_family: min-p over the check's scales"),
        ("shape: binomial deviance, at the basin, of each sample's share of years above its own Weibull depths at AEP "
         f"{', '.join(f'{a:g}' for a in nulls.SHAPE_AEPS)} from the SST's exceedance at those depths"),
        "subbasins: Anderson-Darling distance of F(record) at the basin and every sub-basin with a record"])

    def add(variant, law, check, scale, observed, null, p, family):
        finite = null[np.isfinite(null)]
        low, mid, high = np.percentile(finite, [5.0, 50.0, 95.0]) if finite.size else (np.nan,) * 3
        table.add(variant=variant, law=law, check=check, scale=scale, observed=num(round(float(observed), 4)), null_p05=num(round(float(low), 4)),
                  null_p50=num(round(float(mid), 4)), null_p95=num(round(float(high), 4)), p=num(float(p)), p_family=num(float(family)))

    for variant, m in measures.items():
        for law in m.laws:
            year_max = m.data[f"year_max_{law}"]
            draws = nulls.null_years(sampled.seed, year_max.shape[0], n, sampled.null_draws)
            if BASIN_SCALE in series and BASIN_SCALE in m.index:
                observed, null = nulls.shape_test(series[BASIN_SCALE], year_max[:, m.index[BASIN_SCALE]].astype(float), draws)
                p, family = nulls.min_p(np.array([observed]), null[:, None])
                add(variant, law, "shape", BASIN_SCALE, observed, null, p[0], family)
            names = [name for name in [BASIN_SCALE, *subbasin_labels(study, m.labels, series)] if name in m.index and name in series]
            if not names:
                continue
            rate, link, curve = m.rates[law], m.link, m.link_survival(law)
            observed, null = np.empty(len(names)), np.empty((sampled.null_draws, len(names)))
            for j, name in enumerate(names):
                k = m.index[name]
                u = annual_cdf(curve[k], rate, year_max[:, k].astype(float), link)
                _, null[:, j] = uniform_distances(u[draws])
                _, observed[j] = uniform_distances(annual_cdf(curve[k], rate, np.sort(series[name]), link))
            p, family = nulls.min_p(observed, null)
            for j, name in enumerate(names):
                add(variant, law, "subbasins", name, observed[j], null[:, j], p[j], family)
    table.write(study.tables)


def write_summary(study: SstStudy, measures: dict[str, Measure], series: dict, years: list[int], header_blob, areas: dict) -> None:
    """Write the maxima, ceilings and caps per scale."""
    from stochastics.transposition.analyzer import weighted_return_period_cap

    point = cell_stack_maxima(study)
    geometry = np.load(study.geometry)
    names = [str(n) for n in geometry["names"]]
    domain_area = float(geometry["domain_area"][0])
    sub_cells = {name: geometry[f"sub{i}_cells"] for i, name in enumerate(names)} | {BASIN_SCALE: geometry["watershed_cells"]}
    sub_area = {name: float(geometry[f"sub{i}_area"][0]) for i, name in enumerate(names)} | {BASIN_SCALE: float(geometry["watershed_area"][0])}
    _, members = scale_table(study)
    whole = basin_area(study)
    table = Table("summary.csv", ["variant", "law", "scale", "area_mi2", "cells", "lambda_per_year", "por_max_in",
                                    "por_max_year", "sst_max_in", "max_storm_date", "max_storm_km", "por_point_max_in",
                                    "sst_point_max_in", "t_cap_point_years", "t_cap_weighted_years", "t_top_pair_years"], [
        f"generator: {SCRIPT}",
        ("t_cap_point: Y / p, Y the catalog's record years and p the scale's area over the domain's (the geometric hit "
        "probability, as the analyzer's); t_cap_weighted: 1 / (lambda p q_max), q_max the law's mass of the storm "
        "holding the scale's deepest pair (weighted_return_period_cap); t_top_pair: 1 / AEP of that single pair, the "
        "curve's own end"),
        (f"point: the deepest 72-hour depth of any watershed cell in the scale; por_point: the same over the record's {len(years)} "
        "annual maxima, from the AORC cell stack when it exists")])
    dates = [s.storm_date.strftime("%Y-%m-%d") for s in header_blob.storms]
    exposure = np.array([1.0 / s.exposure_years for s in header_blob.storms])
    for variant, m in measures.items():
        order = m.data["cell_order"]
        cell_max = m.data["cell_max"]
        lookup = {int(c): v for c, v in zip(order, cell_max, strict=True)}
        placements = int(m.data["placements"])
        for law in m.laws:
            q = np.array(exposure) / exposure.sum() if law == "exposure" else (
                exposure * m.data["weights"] / np.sum(exposure * m.data["weights"]))
            rate = m.rates[law]
            for k, name in enumerate(m.labels):
                if name not in series:
                    continue
                cells = sub_cells[name] if name in sub_cells else np.concatenate([sub_cells[s] for s in members[name]])
                area = sub_area[name] if name in sub_area else sum(sub_area[s] for s in members[name])
                top = int(np.argmax(m.data["storm_max"][:, k]))
                p = area / domain_area
                distance = float(m.data["source_km"][top])
                table.add(variant=variant, law=law, scale=name, area_mi2=num(round(whole if name == BASIN_SCALE else sum(areas[s] for s in (
                    members.get(name) or [name])), 3)), cells=int(np.unique(cells).size), lambda_per_year=num(round(rate, 4)),
                    por_max_in=num(round(float(series[name].max()), 3)), por_max_year=years[int(np.argmax(series[name]))],
                    sst_max_in=num(round(float(m.data["storm_max"][top, k]), 3)), max_storm_date=dates[top],
                    max_storm_km=round(distance),
                    por_point_max_in=num(round(float(np.nanmax(point.flat[np.unique(cells)])), 3)) if point is not None else "",
                    sst_point_max_in=num(round(max(lookup[int(c)] for c in np.unique(cells)), 3)),
                    t_cap_point_years=num(round(float(header_blob.record_years / p), 1)),
                    t_cap_weighted_years=num(round(weighted_return_period_cap(rate, p, 1.0, float(q[top])), 1)),
                    t_top_pair_years=num(round(float(1.0 / -np.expm1(-rate * q[top] / placements)), 1)))
    table.write(study.tables)
    write_caps(study, measures, header_blob, areas, members, domain_area, exposure, float(geometry["watershed_area"][0])
               / float(geometry["watershed_weights"].sum()))


def point_storm(totals: np.ndarray, normal: np.ndarray | None) -> int:
    """Return the storm holding the deepest one-cell pair: the largest cell of ``T_j / A``, the first storm of a tie.

    A cell's depth placed at cell ``c'`` is ``A(c') T_j(c) / A(c)``, so the largest normalized depth ``T_j / A`` ranks the storms by
    what they carry to any one destination cell; on the catalog as found (no grid) it is the storm with the deepest cell. This is a
    ranking, not the maximum over the study's allowed shifts: a storm's reachable destinations depend on its source cell, and a
    storm group's totals are its window chosen on the basin depth, not on the point depth.

    Parameters
    ----------
    totals : numpy.ndarray
        Each storm's total field, ``(storms, rows, columns)``, in.
    normal : numpy.ndarray or None
        The variant's normal grid ``A``, ``(rows, columns)``; None for the catalog as found.

    Returns
    -------
    int
        The storm's index.
    """
    peaks = [float(np.max(np.asarray(field) if normal is None else np.asarray(field) / normal)) for field in totals]
    return int(np.argmax(peaks))


def write_caps(study: SstStudy, measures: dict[str, Measure], header_blob, areas: dict, members: dict, domain_area: float, exposure: np.ndarray,
               cell_area: float) -> None:
    """Write the return-period caps of the basin, the gage scales and one cell (``analyzer``'s point and weighted caps).

    The Point row's storm is ``point_storm`` on the variant's own totals: corrected (``storm_totals_qc.npy``) for a corrected variant,
    over its normal grid.
    """
    from stochastics.study.sst_steps.measure import load_normal, variant_parts
    from stochastics.transposition.analyzer import weighted_return_period_cap

    cell_km = header_blob.grid.cell_width / 1000.0
    shape = (header_blob.grid.rows, header_blob.grid.columns)
    points: dict[str, int] = {}
    found: dict[tuple[str, bool], int] = {}
    for variant in measures:
        grid, qc, _ = variant_parts(variant)
        if (grid, qc) not in found:
            found[grid, qc] = point_storm(np.load(study.totals_qc if qc else study.totals, mmap_mode="r"), load_normal(study, grid, shape))
        points[variant] = found[grid, qc]
    table = Table("tcap.csv", ["variant", "law", "scale", "area_mi2", "p_hit", "t_cap_point_years", "t_cap_weighted_years"], [
        f"generator: {SCRIPT}", ("p_hit: the scale's area over the domain's; t_cap_point: Y / p, Y the catalog's record years; t_cap_weighted: "
        "1 / (lambda p q_max), q_max the law's mass of the storm holding the scale's deepest pair, for Point the storm whose largest "
        f"cell of T / A (the variant's corrected totals over its normal grid) is largest; Point is one {cell_km:g}-km cell")])
    for variant, m in measures.items():
        for law in m.laws:
            q = exposure / exposure.sum() if law == "exposure" else exposure * m.data["weights"] / np.sum(exposure * m.data["weights"])
            rate = m.rates[law]
            for name in members:  # noqa: PLC0206
                k = m.index[name]
                basin = name == BASIN_SCALE
                scale_area = float(np.load(study.geometry)["watershed_area"][0]) if basin else sum(
                    float(measure_area) for measure_area in _mask_areas(study, members[name]))
                p = scale_area / domain_area
                top = int(np.argmax(m.data["storm_max"][:, k]))
                table.add(variant=variant, law=law, scale=name, area_mi2=num(round(basin_area(study) if basin else sum(areas[s] for s in members[name]), 1)),
                          p_hit=num(float(f"{p:.4g}")), t_cap_point_years=num(round(float(header_blob.record_years / p), 0)),
                          t_cap_weighted_years=num(round(weighted_return_period_cap(rate, p, 1.0, float(q[top])), 0)))
            p = cell_area / domain_area
            table.add(variant=variant, law=law, scale="Point", area_mi2=num(round(cell_km ** 2 / KM2_PER_MI2, 1)), p_hit=num(float(f"{p:.4g}")),
                      t_cap_point_years=num(round(float(header_blob.record_years / p), 0)),
                      t_cap_weighted_years=num(round(weighted_return_period_cap(rate, p, 1.0, float(q[points[variant]])), 0)))
    table.write(study.tables)


def _mask_areas(study: SstStudy, names: list[str]) -> list[float]:
    """Return the mask areas of sub-basins, in the geometry's units."""
    geometry = np.load(study.geometry)
    order = [str(n) for n in geometry["names"]]
    return [float(geometry[f"sub{order.index(n)}_area"][0]) for n in names]


def screened_stack(study: SstStudy) -> np.ndarray | None:
    """Return the AORC cell maxima after the spike screen, or None while the stack is incomplete."""
    if not G.stack_complete(study):
        return None
    return np.stack([G.despeckle(field)[0] for field in G.load_stack(study)[0]])


def cell_stack_maxima(study: SstStudy) -> np.ndarray | None:
    """Return each cell's record maximum from the screened stack, or None while it is incomplete."""
    stack = screened_stack(study)
    return None if stack is None else np.nanmax(stack, axis=0)


def write_season(study: SstStudy, measures: dict[str, Measure]) -> None:
    """Write the monthly storm rates at the basin scale, observed and SST."""
    table = Table("season.csv", ["variant", "law", "depth_above_in", "month", "per_year"], [
        f"generator: {SCRIPT}", ("sst: lambda x the mass of the pairs above the depth at BA in the storm's month; "
        "por: climatology/monthly_rates.csv")])
    for row in read_commented_csv(study.climatology / "monthly_rates.csv"):
        table.add(variant="por", law="", depth_above_in=row["depth_above_in"], month=row["month"], per_year=row["observed_per_year"])
    for variant, m in measures.items():
        for law in m.laws:
            a = m.law_index(law)
            for k, depth in enumerate(MONTH_DEPTHS_IN):
                for month in range(12):
                    table.add(variant=variant, law=law, depth_above_in=num(depth), month=month + 1, per_year=num(round(
                        float(m.rates[law] * m.data["month_mass"][a, month, k, m.index[BASIN]]), 5)))
    table.write(study.tables)


def write_structure(study: SstStudy, measures: dict[str, Measure], series: dict, storms: dict, areas: dict, header_blob) -> None:
    """Write the intersite correlations, their exponential fits and the depth per basin inch; each needs sub-basins of a record to compare."""
    geometry = np.load(study.geometry)
    names = [str(n) for n in geometry["names"]]
    if not all(name in series for name in names) or len(names) < 3:
        omit(study.tables, "correlation.csv", "correlation_fits.csv")
    if not all(name in series for name in names):
        omit(study.tables, "structure.csv")
        return
    correlated = len(names) >= 3
    centres = []
    columns = header_blob.grid.columns
    cell_km = header_blob.grid.cell_width / 1000.0
    for i in range(len(names)):
        rows, cols = np.divmod(geometry[f"sub{i}_cells"].astype(np.int64), columns)
        w = geometry[f"sub{i}_weights"]
        centres.append((np.average(rows, weights=w) * cell_km, np.average(cols, weights=w) * cell_km))
    centres = np.array(centres)
    upper = np.triu_indices(len(names), 1)
    distance = np.hypot(*(centres[upper[0]] - centres[upper[1]]).T)
    deep = [s for s in storms.values() if s[BASIN] > GIVEN_IN]
    event_por = np.array([[s[n] for n in names] for s in deep])
    ams_por = np.array([series[n] for n in names])
    header = [f"generator: {SCRIPT}", (f"pairs: {len(names)} sub-basins, centroid distances; kind ams: Pearson correlation of "
              f"the annual maxima (SST: {study.recipe.sampling.rainfall.years} seeded Poisson years); kind event: Pearson correlation over "
              f"basin storms deeper than {GIVEN_IN:g} in (POR: {len(deep)} storms; SST: exact, from the pair measure)")]
    table = Table("correlation.csv", ["variant", "law", "kind", "a", "b", "distance_km", "r"], header)
    fits = Table("correlation_fits.csv", ["variant", "law", "kind", "c", "length_km", "rmse", "mean_r"], header)

    def emit(variant: str, law: str, kind: str, matrix: np.ndarray) -> None:
        if not correlated:
            return
        r = matrix[upper]
        c, length, rmse = exponential_fit(distance, r)
        fits.add(variant=variant, law=law, kind=kind, c=num(round(c, 4)), length_km=num(round(length, 1)),
                 rmse=num(round(rmse, 4)), mean_r=num(round(float(r.mean()), 4)))
        for i, j, value, h in zip(upper[0], upper[1], r, distance, strict=True):
            table.add(variant=variant, law=law, kind=kind, a=int(i), b=int(j), distance_km=num(round(float(h), 1)),
                      r=num(round(float(value), 3)))

    emit("por", "", "ams", pearson(ams_por.T))
    emit("por", "", "event", pearson(event_por))
    per_inch = Table("structure.csv", ["variant", "law", "subbasin", "area_mi2", "ratio"], [
        f"generator: {SCRIPT}", (f"ratio: the mean of sub-basin depth / basin depth over basin storms deeper than {GIVEN_IN:g} "
        f"in; POR {len(deep)} storms, SST exact")])
    basin_depth = np.array([s[BASIN] for s in deep])
    for k, name in enumerate(names):
        per_inch.add(variant="por", law="", subbasin=name, area_mi2=num(round(areas[name], 3)),
                     ratio=num(round(float(np.mean(event_por[:, k] / basin_depth)), 4)))
    given = BASIN_GIVEN_IN.index(GIVEN_IN)
    for variant, m in measures.items():
        positions = [m.index[n] for n in names]
        for law in m.laws:
            a = m.law_index(law)
            mass = m.data["given_mass"][a, given]
            mean = m.data["first"][a, given, positions] / mass
            second = m.data["second"][a, given][np.ix_(positions, positions)] / mass
            covariance = second - np.outer(mean, mean)
            sd = np.sqrt(np.diag(covariance))
            emit(variant, law, "event", covariance / np.outer(sd, sd))
            emit(variant, law, "ams", pearson(m.data[f"year_max_{law}"][:, positions]))
            for k, name in enumerate(names):
                per_inch.add(variant=variant, law=law, subbasin=name, area_mi2=num(round(areas[name], 3)),
                             ratio=num(round(float(m.data["ratio"][a, given, positions[k]] / mass), 4)))
    for t in (table, fits, per_inch) if correlated else (per_inch,):
        t.write(study.tables)


def dispersion_p(dispersion: float, years: int) -> float:
    """Return the upper chi-square p of a storm-count dispersion against Poisson.

    Parameters
    ----------
    dispersion : float
        The variance over the mean of the storms per water year.
    years : int
        The water years counted.

    Returns
    -------
    float
        The p value, NaN when the dispersion is not finite (no storms in any year).
    """
    if not math.isfinite(dispersion):
        return math.nan
    return float(ChiSquared(years - 1).ccdf((years - 1) * dispersion))


def write_lambda(study: SstStudy, measures: dict[str, Measure], series: dict, years: list[int]) -> None:
    """Write the G6 anchors and the rates by scale, with the storm-count likelihood and the dispersion."""
    anchors = np.array(study.anchors_t, dtype=float)
    diagnostic = np.array(study.diagnostic_anchors_t, dtype=float)
    every = np.concatenate([anchors, diagnostic])
    counts: dict[tuple[str, float], list[int]] = {}
    for row in read_commented_csv(study.tables / "por_storm_counts.csv"):
        counts.setdefault((row["scale"], float(row["depth_above_in"])), []).append(int(row["storms"]))
    scales = sorted({scale for scale, _ in counts}, key=lambda s: (s != BASIN, s))
    record_years = len(next(iter(counts.values())))
    sampled = study.recipe.sampling.rainfall
    header = [f"generator: {SCRIPT}", ("g6: lambda_T = -ln(1 - 1/T) / S(Q_T) at the Weibull anchors of the scale's own AMS; "
              f"lambda_hat the median of {anchors.tolist()}; {sampled.rate_resamples} shared year resamples, ratio paired with BA; "
              f"mle: storms deeper than {COUNT_BINS_IN[0]:g} in over {record_years} water years / (years S); exact Poisson "
              f"interval; shape: deviance over the bins {COUNT_BINS_IN[:-1]} with their open top, chi-square")] + link_lines(measures)
    table = Table("lambda_scales.csv", ["variant", "law", "scale", "g6", "g6_ratio", "ratio_p05", "ratio_p95", "mle", "mle_p05",
                                          "mle_p95", "shape_p"], header)
    anchor_table = Table("lambda_anchors.csv", ["variant", "law", "anchor_t_years", "anchor_depth_in", "severity",
                                                  "lambda_t_per_year", "in_set"], header)
    rng = np.random.default_rng(sampled.seed)
    resamples = rng.integers(0, len(years), size=(sampled.rate_resamples, len(years)))
    for variant, m in measures.items():
        for law in m.laws:
            curve, split = m.survival(law), m.link_survival(law)
            ba = curve[m.index[BASIN]]
            depths = weibull_anchor_depths(series[BASIN], every)
            rates = g6_rate(split[m.index[BASIN]], depths, every, m.link)
            for t, q, r in zip(every, depths, rates, strict=True):
                anchor_table.add(variant=variant, law=law, anchor_t_years=num(t), anchor_depth_in=num(round(float(q), 4)),
                                 severity=num(float(severity(ba, np.array([q]))[0])), lambda_t_per_year=num(round(float(r), 3)),
                                 in_set=str(bool(t in anchors)))

            def hat(sample: np.ndarray, k: int) -> float:
                return float(np.median(g6_rate(split[k], weibull_anchor_depths(sample, anchors), anchors, m.link)))  # noqa: B023

            boot_ba = np.array([hat(series[BASIN][r], m.index[BASIN]) for r in resamples])
            for scale in scales:
                k = m.index[scale]
                g6 = hat(series[scale], k)
                ratio = np.array([hat(series[scale][r], k) for r in resamples]) / boot_ba
                total = {t: int(np.sum(counts[(scale, t)])) for t in COUNT_BINS_IN[:-1]}
                top = severity(curve[k], np.array(COUNT_BINS_IN[:-1]))
                mle = total[2.0] / (record_years * top[0])
                low, high = poisson_interval(total[2.0])
                observed = np.array([total[2.0] - total[3.0], total[3.0] - total[4.0], total[4.0]], dtype=float)
                expected = mle * record_years * np.array([top[0] - top[1], top[1] - top[2], top[2]])
                deviance = 2.0 * float(np.sum(np.where(observed > 0, observed * np.log(np.maximum(observed, 1e-300) / expected), 0.0)
                                              - (observed - expected)))
                table.add(variant=variant, law=law, scale=scale, g6=num(round(g6, 3)), g6_ratio=num(round(g6 / hat(series[BASIN], m.index[BASIN]), 3)),
                          ratio_p05=num(round(float(column_percentiles(np.reshape(ratio, (-1, 1)), 0.05)[0][0]), 3)), ratio_p95=num(round(float(column_percentiles(np.reshape(ratio, (-1, 1)), 0.95)[0][0]), 3)),
                          mle=num(round(float(mle), 3)), mle_p05=num(round(float(low / (record_years * top[0])), 3)),
                          mle_p95=num(round(float(high / (record_years * top[0])), 3)),
                          shape_p=num(round(float(ChiSquared(2).ccdf(deviance)), 3)))
    table.write(study.tables)
    anchor_table.write(study.tables)
    dispersion = Table("dispersion.csv", ["scale", "depth_above_in", "mean", "variance", "dispersion", "p", "none_observed",
                                            "none_poisson"], [f"generator: {SCRIPT}", ("dispersion: the variance / mean of the storms per "
                                                              "water year; p the chi-square test of 1; none_poisson exp(-mean)")])
    for (scale, depth), values in counts.items():
        sample = np.array(values, dtype=float)
        mean, variance = sample.mean(), sample.var(ddof=1)
        d = variance / mean if mean > 0.0 else math.nan  # no storm above the depth: undefined, without 0 / 0
        dispersion.add(scale=scale, depth_above_in=num(depth), mean=num(round(float(mean), 3)), variance=num(round(float(variance), 3)),
                       dispersion=num(round(float(d), 3)), p=num(round(dispersion_p(float(d), sample.size), 4)),
                       none_observed=num(round(float(np.mean(sample == 0)), 3)), none_poisson=num(round(float(np.exp(-mean)), 3)))
    dispersion.write(study.tables)


def write_anchor_sets(study: SstStudy, measures: dict[str, Measure], series: dict) -> None:
    """Write each anchor set's rate and its curves against the record, beside the calibration's; nothing when the study names no set.

    A set's rate is the run's own rate times the ratio of the set's G6 median to the calibration's, both on the basin's binned
    survival and the annual maxima the measure calibrates on, so the calibration row is the run itself. A rate scales the
    survival and leaves its shape, so every curve follows exactly from 1 - exp(-lambda S(x)), with no new measure.

    Parameters
    ----------
    study : SstStudy
        The study; ``anchor_sets.csv`` is written among its tables.
    measures : dict of str to Measure
        The exact measures by variant.
    series : dict of str to numpy.ndarray
        Each scale's annual maxima, inches, as ``record`` returns them.

    Raises
    ------
    ValueError
        If an anchor set holds a return period outside the record's plotting positions.
    """
    if not study.anchor_sets:
        omit(study.tables, "anchor_sets.csv")
        return
    ams = anchor_series(study)
    sets = {CALIBRATION_ANCHORS: study.anchors_t, **study.anchor_sets}
    aeps = np.array(ANCHOR_AEPS)
    header = [f"generator: {SCRIPT}", (f"lambda: the run's rate times median G6 of the set over median G6 of {CALIBRATION_ANCHORS} "
              f"{list(study.anchors_t)}, on the basin's survival; percent: 100 (SST depth / record's Weibull depth - 1) at the AEP; "
              "sub-basins: the median and the half 10-90 % spread of their percents")]
    table = Table("anchor_sets.csv", ["variant", "law", "set", "anchors_t", "lambda_per_year", "lambda_ratio", "aep", "basin_percent",
                                      "subbasin_median_percent", "subbasin_spread_percent"], header)
    for variant, m in measures.items():
        subbasins = subbasin_labels(study, m.labels, series)
        for law in m.laws:
            curve = m.link_survival(law)

            def g6(name: str, anchors: tuple[float, ...]) -> float:
                t = np.array(anchors, dtype=float)
                try:
                    depths = weibull_anchor_depths(ams, t)
                except ValueError as error:
                    raise ValueError(f"Anchor set {name!r}: {error}") from error
                return float(np.median(g6_rate(curve[m.index[BASIN]], depths, t, m.link)))  # noqa: B023

            base = g6(CALIBRATION_ANCHORS, study.anchors_t)
            for name, anchors in sets.items():
                ratio = g6(name, anchors) / base
                rate = m.rates[law] * ratio

                def percent(scale: str) -> np.ndarray:
                    return 100.0 * (quantiles_at(curve[m.index[scale]], rate, aeps, m.link) / weibull_anchor_depths(series[scale], 1.0 / aeps) - 1.0)  # noqa: B023

                basin = percent(BASIN)
                spread = np.array([percent(s) for s in subbasins]).reshape(len(subbasins), aeps.size)
                for k, aep in enumerate(aeps):
                    column = np.sort(spread[:, k][np.isfinite(spread[:, k])])
                    median = float(np.median(column)) if column.size else np.nan
                    half = (column[int(0.9 * (column.size - 1))] - column[int(0.1 * (column.size - 1))]) / 2.0 if column.size else np.nan
                    table.add(variant=variant, law=law, set=name, anchors_t=" ".join(f"{t:g}" for t in anchors),
                              lambda_per_year=num(round(rate, 4)), lambda_ratio=num(round(ratio, 4)), aep=num(float(aep)),
                              basin_percent=num(round(float(basin[k]), 2)), subbasin_median_percent=num(round(median, 2)),
                              subbasin_spread_percent=num(round(float(half), 2)))
    table.write(study.tables)


def write_rate_curves(study: SstStudy, measures: dict[str, Measure], record_years: int) -> None:
    """Write storms per year above each depth, exact SST and record, at the basin and gage scales."""
    storms: dict[str, list[float]] = {}
    for row in read_commented_csv(study.tables / "por_scale_storms.csv"):
        storms.setdefault(row["scale"], []).append(float(row["depth_in"]))
    years = float(record_years)
    table = Table("rate_curves.csv", ["variant", "law", "scale", "depth_in", "per_year"], [
        f"generator: {SCRIPT}", ("sst: lambda S(x), the exact rate of pairs above the depth; por: the scale's declustered storms above "
        f"the depth over {record_years} water years")])
    depths = np.round(np.arange(1.0, 12.0 + 1e-9, 0.25), 2)
    for scale, values in storms.items():
        sample = np.array(values)
        for d in depths:
            rate = float(np.sum(sample > d)) / years
            if rate > 0:
                table.add(variant="por", law="", scale=scale, depth_in=num(float(d)), per_year=num(round(rate, 4)))
    for variant, m in measures.items():
        for law in m.laws:
            curve = m.survival(law)
            for scale in storms:
                rates = m.rates[law] * severity(curve[m.index[scale]], depths)
                for d, r in zip(depths, rates, strict=True):
                    if r > 1e-5:
                        table.add(variant=variant, law=law, scale=scale, depth_in=num(float(d)), per_year=num(float(f"{r:.4g}")))
    table.write(study.tables)


def subbasin_cell_weights(geometry) -> dict[str, dict[int, float]]:
    """Return each sub-basin's 4-km cells and their mask weights, from the geometry's ``sub<i>_cells`` and ``sub<i>_weights``."""
    weight_of: dict[str, dict[int, float]] = {}
    for i, name in enumerate(str(n) for n in geometry["names"]):
        for cell, w in zip(geometry[f"sub{i}_cells"].tolist(), geometry[f"sub{i}_weights"].tolist(), strict=True):
            weight_of.setdefault(name, {})[int(cell)] = float(w)
    return weight_of


def scale_cell_weights(weight_of: dict[str, dict[int, float]], members: list[str]) -> dict[int, float]:
    """Return a scale's cells and weights: its sub-basins' mask weights summed cell by cell, in the sub-basins' order."""
    out: dict[int, float] = {}
    for name in members:
        for cell, w in weight_of[name].items():
            out[cell] = out.get(cell, 0.0) + w
    return out


def write_arf(study: SstStudy, measures: dict[str, Measure], series: dict) -> None:
    """Write the areal reduction factors: scale depth over the weighted mean of its cell depths at the same AEP."""
    stack = screened_stack(study)
    if stack is None:
        return
    geometry = np.load(study.geometry)
    names = [str(n) for n in geometry["names"]]
    _, members = scale_table(study)
    scales = {scale: parts for scale, parts in ({name: [name] for name in names} | members).items() if scale in series}
    aeps = np.array(ARF_AEPS)
    table = Table("arf.csv", ["variant", "scale", "aep", "arf"], [
        f"generator: {SCRIPT}", ("arf: the scale's depth at the AEP over the mask-weighted mean of its 4-km cells' depths at that AEP; sst: exact, "
        "exposure law; por: Weibull depths of the scale's AMS and of each cell's screened AMS (rainfall_grids.despeckle)")])
    weight_of = subbasin_cell_weights(geometry)

    def weights_for(scale: str) -> dict[int, float]:
        return scale_cell_weights(weight_of, scales[scale])

    flat = stack.reshape(stack.shape[0], -1)
    cells_all = sorted({c for name in names for c in weight_of[name]})
    por_depth = {c: weibull_anchor_depths(flat[:, c], 1.0 / aeps) for c in cells_all}
    for scale in scales:
        w = weights_for(scale)
        total = sum(w.values())
        point = sum(v * por_depth[c] for c, v in w.items()) / total
        ratio = weibull_anchor_depths(series[scale], 1.0 / aeps) / point
        for a, value in zip(aeps, ratio, strict=True):
            table.add(variant="por", scale=scale, aep=num(float(a)), arf=num(round(float(value), 4)))
    if any(m.link.coupled for m in measures.values()):
        table.header.append("sst: none under the water-year-coupled law, whose link reads each pair's basin depth class, which the point "
                            "measure of the cells does not split")
    for variant, m in measures.items():
        path = study.work / f"{variant.split('-l')[0]}-points.npz"
        if not path.exists() or m.link.coupled:
            continue
        data = np.load(path)
        rate = m.rates["exposure"]
        curves = survival_at_edges(data["mass"])
        depth = {int(c): quantiles_at(curves[i], rate, aeps, m.link) for i, c in enumerate(data["cells"].tolist())}
        survival = m.survival("exposure")
        for scale in scales:
            w = weights_for(scale)
            total = sum(w.values())
            point = sum(v * depth[c] for c, v in w.items()) / total
            ratio = quantiles_at(survival[m.index[scale]], rate, aeps, m.link) / point
            for a, value in zip(aeps, ratio, strict=True):
                table.add(variant=variant, scale=scale, aep=num(float(a)), arf=num(round(float(value), 4)))
    table.write(study.tables)


def normal_label(grid: str) -> str:
    """Return the name a normalized catalog and its tables give a grid: ``isopercentile`` for Atlas 14."""
    return ATLAS_LABEL if grid == PREFERRED_GRID else grid


def resolve(study: SstStudy, measures: dict[str, Measure]) -> ResolvedRecipe:
    """Return what the study's recipe means: its catalog, normalization record, storm weights, rate and year rule.

    The rate is the recipe's fixed rate, or the measure's from the G6 rule; a counted rate is always the counted measure's.
    """
    recipe, grid = study.recipe, resolved_grid(study)
    weights = study.tables / f"storm_weights_{grid}.csv"
    rate = recipe.arrival_rate
    stem = "source-qc" if grid == "none" else f"{grid}-qc"
    if recipe.arrivals.rate == COUNTED:
        rate = measures[f"{stem}-{COUNTED}"].rates[recipe.storm_law]
    if not rate:
        rate = measures[stem].rates[recipe.storm_law]
    catalog = study.catalog if grid == "none" else study.catalog.with_name(f"{study.catalog.stem}-{normal_label(grid)}{study.catalog.suffix}")
    normalization = None if grid == "none" else study.out_dir / "isopercentile" / ("normalization.json" if grid == PREFERRED_GRID else f"normalization_{grid}.json")
    return ResolvedRecipe(recipe, grid, catalog, normalization, weights if recipe.storm_law == "seasonal" else None, rate,
                          recipe.initial_conditions.mode == "per-year")


def write_recipe(study: SstStudy, measures: dict[str, Measure], header_blob) -> None:
    """Write the rates and seasonal weights of the AORC grids and the record of the default recipe."""
    table = Table("recipe_rates.csv", ["grid", "law", "lambda_per_year"], [f"generator: {SCRIPT}", ("G6 rate of each AORC grid on the corrected "
                    "catalog (rainfall_exact.py)")])
    grids = [PREFERRED_GRID, "aorc-2", "aorc-10", FALLBACK_GRID]
    resolved = resolved_grid(study)
    if resolved not in (*grids, "none", PREFERRED_GRID):
        grids.append(resolved)
    for grid in grids:
        m = measures.get(f"{grid}-qc")
        if m is None:
            continue
        for law in m.laws:
            table.add(grid=grid, law=law, lambda_per_year=num(m.rates[law]))
        weights = Table(f"storm_weights_{grid}.csv", ["storm_index", "storm_date", "day_of_year", "weight"], [f"generator: {SCRIPT}",
                          f"seasonal storm weight fitted on the {grid} measure (rainfall_exact.fit_weights_and_rates)",
                          "theta: " + " ".join(repr(float(t)) for t in m.data["theta"])])
        days = day_of_year([s.storm_date for s in header_blob.storms])
        for j, storm in enumerate(header_blob.storms):
            weights.add(storm_index=j, storm_date=storm.storm_date.strftime("%Y-%m-%d"), day_of_year=int(days[j]), weight=num(float(m.data["weights"][j])))
        weights.write(study.tables)
    table.write(study.tables)
    (study.tables / "recipe.json").write_bytes((json.dumps(resolve(study, measures).to_dict(), indent=1, sort_keys=True) + "\n").encode("utf-8"))


def write_stability(study: SstStudy, measures: dict[str, Measure], series: dict) -> None:
    """Write the odd-even stability of each AORC grid, cell by cell and in the curves, and its full-record skill; it reads the sub-basins' records."""
    geometry = np.load(study.geometry)
    names = [str(n) for n in geometry["names"]]
    if not all(name in series for name in names):
        omit(study.tables, "grid_stability.csv")
        return
    table = Table("grid_stability.csv", ["grid", "grid_rms_percent", "basin_rms_percent", "curve_spread_median", "curve_spread_max", "lambda_spread",
                                           "median_05", "median_01", "rain_rms", "sites_failing"], [
        f"generator: {SCRIPT}", ("grid and basin rms: the RMS of 100 ln(odd / even) over the domain's and the watershed's cells; curve spread: the absolute difference of "
        "the two grids' sub-basin depths at AEP 0.5, in percent of the record; lambda spread: the odd-even difference in percent of the mean; medians: "
        f"the full-record curves against the record, {len(names)} sub-basins, storm law {STABILITY_LAW}; rain_rms: rain per basin inch")])
    structure = read_commented_csv(study.tables / "structure.csv")
    record = {r["subbasin"]: float(r["ratio"]) for r in structure if r["variant"] == "por"}
    anchors = read_commented_csv(study.tables / "anchors.csv")
    field = json.loads(next(line for line in (study.tables / "gof.csv").read_text("utf-8").splitlines() if line.startswith("# field:")).split(":", 1)[1])

    def at(variant: str, aep: str) -> dict[str, float]:
        return {r["scale"]: float(r["ratio"]) for r in anchors if r["variant"] == variant and r["law"] == STABILITY_LAW and r["aep"] == aep and r["scale"] in names}

    for grid in ("aorc-mean", "aorc-2", "aorc-10"):
        odd_name, even_name, full = f"{grid}-odd-qc", f"{grid}-even-qc", f"{grid}-qc"
        if not all(v in measures for v in (odd_name, even_name, full)):
            continue
        odd = np.load(study.normals / f"{grid}-odd.npz")["values"]
        even = np.load(study.normals / f"{grid}-even.npz")["values"]
        ratio = 100.0 * np.log(odd / even)
        spread = np.abs(np.array([at(odd_name, "0.5")[n] - at(even_name, "0.5")[n] for n in names])) * 100.0
        rate_odd, rate_even = measures[odd_name].rates[STABILITY_LAW], measures[even_name].rates[STABILITY_LAW]
        own = {r["subbasin"]: float(r["ratio"]) for r in structure if r["variant"] == full and r["law"] == STABILITY_LAW}
        table.add(grid=grid, grid_rms_percent=num(round(float(np.sqrt(np.mean(ratio.flat[geometry["domain_cells"]] ** 2))), 3)),
                  basin_rms_percent=num(round(float(np.sqrt(np.mean(ratio.flat[geometry["watershed_cells"]] ** 2))), 3)),
                  curve_spread_median=num(round(float(np.median(spread)), 3)), curve_spread_max=num(round(float(spread.max()), 3)),
                  lambda_spread=num(round(float(200.0 * abs(rate_odd - rate_even) / (rate_odd + rate_even)), 3)),
                  median_05=num(round(float(100.0 * (np.median(list(at(full, "0.5").values())) - 1.0)), 3)),
                  median_01=num(round(float(100.0 * (np.median(list(at(full, "0.1").values())) - 1.0)), 3)),
                  rain_rms=num(round(float(np.sqrt(np.mean([(100.0 * (own[n] / record[n] - 1.0)) ** 2 for n in names]))), 3)),
                  sites_failing=field[f"{full}/{STABILITY_LAW}"]["sites_below"])
    table.write(study.tables)


def write_run_settings(study: SstStudy, measures: dict[str, Measure], header_blob) -> None:
    """Write what each run holds and calibrated: the catalog's size, the placements, the rate and the seasonal weight range."""
    table = Table("run_settings.csv", ["variant", "law", "storms", "placements", "duration_hours", "record_years", "lambda_per_year", "weight_min", "weight_max"], [
        f"generator: {SCRIPT}", "storms and placements of the catalog; lambda the run's G6 or fixed rate; weights: the seasonal selection weight's range, 1 under the exposure law"])
    for variant, m in measures.items():
        weights = m.data["weights"]
        for law in m.laws:
            seasonal = law == "seasonal"
            table.add(variant=variant, law=law, storms=weights.size, placements=int(m.data["placements"]), duration_hours=num(float(header_blob.duration_hours)),
                      record_years=num(float(header_blob.record_years)), lambda_per_year=num(round(m.rates[law], 4)),
                      weight_min=num(round(float(weights.min()), 3) if seasonal else 1.0), weight_max=num(round(float(weights.max()), 3) if seasonal else 1.0))
    table.write(study.tables)


def write_moments(study: SstStudy, measures: dict[str, Measure], series: dict) -> None:
    """Write the L-moment ratios of the annual maxima, record and exact SST, of the sub-basins with their discordancy and of the basin."""
    from pynumerics.statistics import linear_moments

    first = next(iter(measures.values()))
    names = subbasin_labels(study, first.labels, series)
    basin = [BASIN_SCALE] if BASIN_SCALE in series and BASIN_SCALE in first.index else []
    if not names and not basin:
        omit(study.tables, "lmoments.csv")
        return
    table = Table("lmoments.csv", ["variant", "law", "scale", "l1", "l_cv", "t3", "t4", "discordancy"], [
        f"generator: {SCRIPT}", ("por: sample L-moments (RMC.Numerics); sst: probability-weighted moments of the exact CDF; "
        f"discordancy: Hosking-Wallis D over the {len(names)} sub-basins; the basin's row, {BASIN_SCALE}, holds none")])

    def add(variant: str, law: str, scales: list[str], moments: np.ndarray, sites: bool) -> None:
        ratios = np.column_stack([moments[:, 1] / moments[:, 0], moments[:, 2], moments[:, 3]])
        d = discordancy(ratios) if sites else None
        for k, name in enumerate(scales):
            table.add(variant=variant, law=law, scale=name, l1=num(round(float(moments[k, 0]), 3)), l_cv=num(round(float(ratios[k, 0]), 4)),
                      t3=num(round(float(ratios[k, 1]), 4)), t4=num(round(float(ratios[k, 2]), 4)), discordancy=num(round(float(d[k]), 3)) if sites else "")

    for scales, sites in ((names, True), (basin, False)):
        if scales:
            add("por", "", scales, np.array([linear_moments(series[n]) for n in scales]), sites)
    for variant, m in measures.items():
        for law in m.laws:
            curve = m.link_survival(law)
            for scales, sites in ((names, True), (basin, False)):
                if scales:
                    add(variant, law, scales, np.array([exact_l_moments(curve[m.index[n]], m.rates[law], m.link) for n in scales]), sites)
    table.write(study.tables)


def write_timing(study: SstStudy) -> None:
    """Write the temporal concentration of the storms deeper than 2 in, record and catalog."""
    table = Table("timing.csv", ["source", "storms", "peak_24h_share_p25", "peak_24h_share_p50", "peak_24h_share_p75",
                                   "peak_hour_share_p50"], [
        f"generator: {SCRIPT}", ("peak_24h_share: the largest 24-hour share of the 72-hour basin depth; catalog: each storm's "
        "basin hyetograph at its deepest placement and at its median-depth placement, source catalog, storms deeper than "
        f"{GIVEN_IN:g} in there")])
    fractions: dict[str, np.ndarray] = {}
    for row in read_commented_csv(study.tables / "por_timing.csv"):
        fractions.setdefault(row["storm"], np.zeros(72))[int(row["hour"])] = float(row["fraction"])
    observed = np.array(list(fractions.values()))

    def add(source: str, shares: np.ndarray) -> None:
        cumulative = np.concatenate([np.zeros((shares.shape[0], 1)), np.cumsum(shares, axis=1)], axis=1)
        peak = (cumulative[:, 24:] - cumulative[:, :-24]).max(axis=1)
        p25, p50, p75 = (float(v) for v in column_percentiles(np.reshape(peak, (-1, 1)), [0.25, 0.5, 0.75])[0][:, 0])
        table.add(source=source, storms=shares.shape[0], peak_24h_share_p25=num(round(p25, 3)),
                  peak_24h_share_p50=num(round(p50, 3)),
                  peak_24h_share_p75=num(round(p75, 3)),
                  peak_hour_share_p50=num(round(float(np.median(shares.max(axis=1))), 3)))

    add("por", observed)
    path = study.work / "storm_hyetographs.npy"
    if path.exists():
        hyetographs = np.load(path)
        for k, label in enumerate(("catalog, deepest placement", "catalog, median placement")):
            total = hyetographs[:, k].sum(axis=1)
            keep = total > GIVEN_IN
            add(label, hyetographs[keep, k] / total[keep, None])
    table.write(study.tables)


def write_quality(study: SstStudy, header_blob) -> None:
    """Write the catalog's hourly screen: the storms with the largest hourly cell depths."""
    quality = np.load(study.work / "storm_quality.npy")
    table = Table("catalog_quality.csv", ["storm", "storm_date", "largest_hourly_in", "cell_hours_flagged"], [
        f"generator: {SCRIPT}", (f"screen: the largest hourly depth of any catalog cell per storm and the cell-hours above "
        f"{HOURLY_FLAG_IN:g} in; the deepest {QUALITY_ROWS} storms of {quality.shape[0]}")])
    for j in np.argsort(-quality[:, 0], kind="stable")[:QUALITY_ROWS].tolist():
        table.add(storm=j, storm_date=header_blob.storms[j].storm_date.strftime("%Y-%m-%d"),
                  largest_hourly_in=num(round(float(quality[j, 0]), 2)), cell_hours_flagged=int(quality[j, 1]))
    table.write(study.tables)


def write_qc_effect(study: SstStudy, measures: dict[str, Measure], series: dict) -> None:
    """Write what the catalog corrections changed: curve depths and the deepest pair, as found and corrected."""
    if "source" not in measures or "source-qc" not in measures:
        return
    found, fixed = measures["source"], measures["source-qc"]
    table = Table("qaqc_effect.csv", ["scale", "aep", "found_in", "corrected_in", "change_percent"], [
        f"generator: {SCRIPT}", ("the source catalog's exposure curve as found and after catalog_qaqc.py; aep 0 reads the deepest pair; "
        "the rates are each catalog's own G6 rate")])
    aeps = np.array([0.5, 0.1, 0.01, 0.001])
    curve_found, curve_fixed = found.link_survival("exposure"), fixed.link_survival("exposure")
    for k, name in enumerate(found.labels):
        if name not in series:
            continue
        before = quantiles_at(curve_found[k], found.rates["exposure"], aeps, found.link)
        after = quantiles_at(curve_fixed[k], fixed.rates["exposure"], aeps, fixed.link)
        rows = list(zip(aeps.tolist(), before.tolist(), after.tolist(), strict=True))
        rows.append((0.0, float(found.data["storm_max"][:, k].max()), float(fixed.data["storm_max"][:, k].max())))
        for aep, a, b in rows:
            if np.isfinite(a) and np.isfinite(b) and a > 0:
                table.add(scale=name, aep=num(aep), found_in=num(round(a, 3)), corrected_in=num(round(b, 3)),
                          change_percent=num(round(100.0 * (b / a - 1.0), 3)))
    table.write(study.tables)


def write_homogeneity(study: SstStudy, record_years: int) -> None:
    """Write the domain's L-moment statistics by distance band and the lattice of cell statistics (needs the stack)."""
    from pynumerics.distributions import KappaFour
    from stochastics.domain.grow.homogeneity import discordancy_critical

    if not G.stack_complete(study) or not (study.work / "cell_stats.npz").exists():
        print("[homogeneity] the AORC stack is not complete; skipped", flush=True)
        return
    _header_blob, grid = load_grid(study)
    geometry = np.load(study.geometry)
    stats = np.load(study.work / "cell_stats.npz")
    depth = G.load_stack(study)[0]
    domain = np.zeros((grid.rows, grid.columns), dtype=bool)
    domain.flat[geometry["domain_cells"]] = True
    rows, columns = np.divmod(geometry["watershed_cells"].astype(np.int64), grid.columns)
    centre = (rows.mean(), columns.mean())
    lattice_rows = np.arange(0, grid.rows, LATTICE_CELLS)
    lattice_columns = np.arange(0, grid.columns, LATTICE_CELLS)
    cell_km = grid.cell_width / 1000.0

    def normal_grid(name: str) -> np.ndarray:
        path = study.normals / f"{name}.npz"
        return np.load(path)["values"] if path.exists() else np.full((grid.rows, grid.columns), np.nan)

    atlas, aorc, aorc_10, aorc_mean = normal_grid(PREFERRED_GRID), normal_grid("aorc-2"), normal_grid("aorc-10"), normal_grid(FALLBACK_GRID)
    table = Table("domain_map.csv", ["row", "column", "in_domain", "distance_km", "mean_ams_in", "l_cv", "l_skew", "mean_day",
                                       "concentration", "atlas14_100_in", "aorc_2_in", "aorc_10_in", "aorc_mean_in"], [
        f"generator: {SCRIPT}", (f"lattice: every {LATTICE_CELLS}th catalog cell, the cell's own {record_years} annual maxima (one {cell_km:g}-km cell, "
        "not a basin-sized kernel)")])
    sites = []
    for r in lattice_rows.tolist():
        for c in lattice_columns.tolist():
            mean = float(stats["mean"][r, c])
            if not np.isfinite(mean):
                continue
            distance = float(np.hypot(r - centre[0], c - centre[1])) * cell_km
            table.add(row=r, column=c, in_domain=int(domain[r, c]), distance_km=round(distance), mean_ams_in=num(round(mean, 3)),
                      l_cv=num(round(float(stats["l_cv"][r, c]), 4)), l_skew=num(round(float(stats["l_skew"][r, c]), 4)),
                      mean_day=num(round(float(stats["mean_day"][r, c]), 1)),
                      concentration=num(round(float(stats["concentration"][r, c]), 3)),
                      atlas14_100_in=num(round(float(atlas[r, c]), 3)), aorc_2_in=num(round(float(aorc[r, c]), 3)),
                      aorc_10_in=num(round(float(aorc_10[r, c]), 3)),
                      aorc_mean_in=num(round(float(aorc_mean[r, c]), 3)))
            if domain[r, c]:
                sites.append((r, c, distance))
    table.write(study.tables)
    site = np.array(sites).reshape(-1, 3)
    moments = np.array([[stats["l_cv"][int(r), int(c)], stats["l_skew"][int(r), int(c)], stats["l_kurt"][int(r), int(c)]]
                        for r, c, _ in sites])
    means = np.array([stats["mean"][int(r), int(c)] for r, c, _ in sites])
    days = np.array([stats["mean_day"][int(r), int(c)] for r, c, _ in sites])
    simulations = study.recipe.sampling.rainfall.homogeneity_simulations
    bands = Table("homogeneity.csv", ["band", "sites", "mean_ams_in", "l_cv", "t3", "t4", "mean_day", "discordant_share", "h1"], [
        f"generator: {SCRIPT}", (f"sites: the domain's lattice cells; H1: Hosking-Wallis heterogeneity by {simulations} kappa "
        f"simulations (RMC.Numerics KappaFour by L-moments) of uncorrelated sites of {record_years} years; neighbouring sites are "
        "correlated, so H1 understates the heterogeneity and is descriptive")])
    rng = np.random.default_rng(study.recipe.sampling.rainfall.seed)
    edges_km = list(itertools.pairwise(BANDS_KM))
    n = depth.shape[0]
    for low, high in edges_km:
        chosen = (site[:, 2] >= low) & (site[:, 2] < high)
        if chosen.sum() < 8:
            continue
        ratios = moments[chosen]
        regional = ratios.mean(axis=0)
        kappa = KappaFour(*(float(v) for v in KappaFour.parameters_from_linear_moments(
            [1.0, float(regional[0]), float(regional[1]), float(regional[2])])))
        v_observed = float(ratios[:, 0].std(ddof=0))
        u = rng.random((simulations, int(chosen.sum()), n))
        x = np.asarray(kappa.inverse_cdf(u), dtype=np.float64)
        x.sort(axis=-1)
        i = np.arange(n)
        b0 = x.mean(axis=-1)
        b1 = (x * i).sum(axis=-1) / (n * (n - 1))
        v = ((2 * b1 - b0) / b0).std(axis=1, ddof=0)
        d = discordancy(ratios)
        angle = 2.0 * np.pi * days[chosen] / 365.0
        day = (np.arctan2(np.sin(angle).mean(), np.cos(angle).mean()) % (2.0 * np.pi)) * 365.0 / (2.0 * np.pi)
        label = f"{low:g}-{high:g} km" if np.isfinite(high) else f"beyond {low:g} km"
        bands.add(band=label, sites=int(chosen.sum()), mean_ams_in=num(round(float(means[chosen].mean()), 3)),
                  l_cv=num(round(float(regional[0]), 4)), t3=num(round(float(regional[1]), 4)),
                  t4=num(round(float(regional[2]), 4)), mean_day=num(round(float(day), 1)),
                  discordant_share=num(round(float(np.mean(d > discordancy_critical(max(1, d.size)))), 3)),
                  h1=num(round(float((v_observed - v.mean()) / v.std(ddof=0)), 2)))
    if bands.rows:
        bands.write(study.tables)
    else:
        omit(study.tables, "homogeneity.csv")


def subbasin_areas(study: SstStudy) -> dict[str, float]:
    """Return each sub-basin's area, mi²: the study's mapping, or the rounded areas of ``scales.csv`` in the masks' order.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    dict of str to float
        Each sub-basin's area, mi².
    """
    if study.subbasin_areas is not None:
        return {name: float(area) for name, area in study.subbasin_areas.items()}
    listed = {row["subbasin"]: float(row["area_mi2"]) for row in read_commented_csv(study.scales_csv)}
    names = [str(n) for n in np.load(study.geometry)["names"]]
    return {name: listed[name] for name in names}


def basin_area(study: SstStudy) -> float:
    """Return the basin's area, mi²: the sub-basins' total times the watershed mask's weight over the sub-basin masks' total weight.

    The basin is its own watershed, never the sub-basins' sum: a basin its sub-basins tile keeps their total, one they overrun or leave
    gaps in takes its watershed's share, and a basin-only study's one area is the watershed's.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    float
        The basin's area, mi².
    """
    areas = subbasin_areas(study)
    geometry = np.load(study.geometry)
    inside = sum(float(geometry[f"sub{i}_weights"].sum()) for i in range(len(areas)))
    return sum(areas.values()) * float(geometry["watershed_weights"].sum()) / inside


def run(study: SstStudy, progress=NO_PROGRESS, variants: list[str] | None = None) -> None:
    """Run the ``tables`` step: every table of the available measures.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress, optional
        Counts tables.
    variants : list of str, optional
        The measures. Default the study's, those that exist.
    """
    from pynumerics import initialize

    initialize()
    chosen = variants or [v for v in measure_variants(study) if (study.work / f"{v}.npz").exists()]
    link = study_link(study)
    measures = {v: Measure(study, v, link) for v in chosen}
    if link.is_poisson:
        omit(study.tables, "arrivals.json")
    else:
        study.tables.mkdir(parents=True, exist_ok=True)
        (study.tables / "arrivals.json").write_bytes((json.dumps(link.record(), indent=1, sort_keys=True) + "\n").encode("utf-8"))
    if study.recipe.erl != "computed":
        omit(study.tables, "erl.csv", "erl_radial.csv")
    series, years, storms = record(study)
    areas = subbasin_areas(study)
    header, _ = load_grid(study)
    from stochastics.study.sst_steps import limits as catalog_limits
    from stochastics.study.sst_steps import parent as parent_curve

    bands = catalog_limits.run(study, measures, series)
    steps = [lambda: write_curves(study, measures, series, years, bands), lambda: write_null_checks(study, measures, series, years),
             lambda: write_litmus(study, measures),
             lambda: parent_curve.run(study, measures, series), lambda: write_summary(study, measures, series, years, header, areas),
             lambda: write_season(study, measures), lambda: write_structure(study, measures, series, storms, areas, header),
             lambda: write_lambda(study, measures, series, years), lambda: write_anchor_sets(study, measures, series),
             lambda: write_rate_curves(study, measures, len(years)),
             lambda: write_arf(study, measures, series), lambda: write_recipe(study, measures, header), lambda: write_run_settings(study, measures, header),
             lambda: write_stability(study, measures, series), lambda: write_moments(study, measures, series), lambda: write_timing(study),
             lambda: write_quality(study, header), lambda: write_qc_effect(study, measures, series), lambda: write_homogeneity(study, len(years))]
    for k, step in enumerate(steps):
        step()
        progress.count(k + 1, len(steps))
