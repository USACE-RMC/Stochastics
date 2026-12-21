"""The sampling measures: how weighted event responses integrate into an annual frequency curve.

Every measure reads ``AEP(x) = A(sum_u W_u 1(v_u > x))`` over a unit axis ``u`` (strict exceedance) and inverts
it for the level at an AEP:

========================  =====================  ====================================  ===========================
Measure                   Unit                   Weight                                Link ``A``
========================  =====================  ====================================  ===========================
``StratifiedAnnual``      event                  the stratified weight, both missing-  identity (rainfall and
                                                 event policies, both skip channels     volume designs) or the
                                                                                        Poisson link (storm
                                                                                        transposition)
``AnnualMaximum``         synthetic year         ``1/n`` (naive Monte Carlo) or the    identity; plotting-position
                                                 year's likelihood ratio               inversion
``PoissonEvents``         synthetic year         ``exp(sum log w)`` per year           identity
``EnumeratedPairs``       storm-placement pair   the pair's probability mass           ``-expm1(-lambda s)``
========================  =====================  ====================================  ===========================

Each measure's ``curve`` method reads one realization of one target and returns a ``RealizationCurve``: the
AEP, its Monte Carlo standard error and the tail effective sample size at the level grid, the level and the
flags at the AEP grid, and the masses. ``annualize`` and ``annualize_standard_error`` are the Poisson link of
``PoissonGpdMapping`` (``Tools.Expm1`` below intensity 1e-4), and ``from_weight_scope`` picks a recipe's measure.

Two model-agnostic conformance reads compare a modeled record with an observed one: ``order_statistic_error`` (with
``order_statistic_log_ratios``, ``order_statistic_sse`` and ``percent_error``) is the mean log ratio of the two
annual-maximum samples' order statistics on the upper part of the frequency curve, and ``recession_segments`` finds
the recessions of a daily flow record (``RecessionSegment``).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any

import numpy as np
from pynumerics.distributions import Empirical
from pynumerics.statistics import plotting_positions, weighted_plotting_positions as numerics_weighted_positions

from pynumerics.errors import net_errors
from pynumerics.data import OrderedPairedData
from pynumerics.enums import SortOrder, Transform
from stochastics.postprocess import errors, grids, survival
from stochastics.sampling.annual import estimate_exceedance, self_normalized_exceedance
from stochastics.sampling.cells import COUNT_LAWS, NORMALIZATIONS
from stochastics.uncertainty.exact_curve import ExactRainfallMeasure, sort_with_items
from stochastics.transposition.arrivals import require_same_count_law
from stochastics.transposition.rate import annual_aep_standard_error, annual_exceedance_probabilities

__all__ = [
    "PLOTTING_POSITIONS",
    "AnnualMaximum",
    "EnumeratedPairs",
    "PoissonEvents",
    "RealizationCurve",
    "RecessionSegment",
    "PLUGIN_BIAS_LIMIT",
    "StratifiedAnnual",
    "WaterYearCells",
    "annualize",
    "annualize_standard_error",
    "aep_flags",
    "from_weight_scope",
    "order_statistic_error",
    "order_statistic_log_ratios",
    "order_statistic_sse",
    "percent_error",
    "recession_segments",
    "simulation_effective_years",
    "weighted_plotting_positions",
]

PLOTTING_POSITIONS: dict[str, float] = {"weibull": 0.0, "hazen": 0.5, "gringorten": 0.44}
"""The plotting-position constants alpha of ``(i - alpha) / (n + 1 - 2 alpha)`` the annual-maximum read accepts."""

_POSITION_CAP = 1.0 - 1e-16


@dataclass(frozen=True, eq=False)
class RealizationCurve:
    """One realization's frequency curve for one target.

    Parameters
    ----------
    levels : numpy.ndarray
        The level grid.
    aeps : numpy.ndarray
        The annual exceedance-probability grid.
    aep_at_level : numpy.ndarray
        The AEP at each level.
    standard_error : numpy.ndarray
        Its Monte Carlo standard error (NaN where the measure defines none).
    ess_event : numpy.ndarray
        The tail effective sample size at each level.
    level_at_aep : numpy.ndarray
        The level at each AEP (NaN where undefined).
    flags : numpy.ndarray
        The int32 flag bits of each AEP node (``stochastics.postprocess.errors``).
    unaccounted_mass : float
        The mass surrendered by fully missing strata.
    non_exceeding_mass : float
        The mass non-exceeding at every level.
    rate : float
        The annualizing rate of the Poisson link (NaN when the link is the identity).
    prepared : stochastics.postprocess.survival.Prepared or None
        The survival kernel the curve was read from (None for measures read without it).
    query : numpy.ndarray
        The probabilities the level read used: the AEPs, or the per-storm probabilities under the link.
    aep_at_level_alternative : numpy.ndarray or None
        Under importance sampling, the other normalization's AEP at each level (the self-normalized estimate
        beside an ordinary curve, or the reverse); None otherwise.
    level_reader : callable or None
        For a measure whose levels are not read from the survival kernel (the annual-maximum plotting-position
        or order-statistic read), the function that maps annual AEPs to levels exactly as ``level_at_aep`` was
        read; None for curves read from the kernel.
    distribution : pynumerics.distributions.Empirical or None
        For the annual-maximum measure, the RMC.Numerics distribution of its plotting positions (the sample
        constructor under naive Monte Carlo, the weighted positions in survival orientation under importance
        sampling), which the realization ensemble's expected curve averages; None for curves read from the kernel.
    ess_annual : numpy.ndarray or None
        For the water-year cell measure and the stratified measure read by its identity link (the rainfall- and
        volume-frequency designs), the simulation effective years at each level, ``P (1 - P) / SE^2``: the Monte
        Carlo precision of the estimate expressed as independent synthetic years (``simulation_effective_years``).
        It is not catalog information and not an equivalent record length. None for the other measures.
    relative_plugin_correction : numpy.ndarray or None
        For the water-year cell measure, the second-order plug-in correction over the estimate at each level.
    """

    levels: np.ndarray
    aeps: np.ndarray
    aep_at_level: np.ndarray
    standard_error: np.ndarray
    ess_event: np.ndarray
    level_at_aep: np.ndarray
    flags: np.ndarray
    unaccounted_mass: float
    non_exceeding_mass: float
    rate: float = math.nan
    prepared: survival.Prepared | None = field(default=None, repr=False)
    query: np.ndarray | None = field(default=None, repr=False)
    aep_at_level_alternative: np.ndarray | None = field(default=None, repr=False)
    level_reader: Callable[[np.ndarray], np.ndarray] | None = field(default=None, repr=False)
    distribution: Empirical | None = field(default=None, repr=False)
    ess_annual: np.ndarray | None = field(default=None, repr=False)
    relative_plugin_correction: np.ndarray | None = field(default=None, repr=False)


def _refuse_coupled(arrivals: Any, where: str) -> None:
    """Refuse the water-year-coupled count law where the response need not be the reference-scale depth.

    Parameters
    ----------
    arrivals : arrival model or None
        The count law.
    where : str
        The refusing member, for the message.

    Raises
    ------
    ValueError
        For a ``water-year-coupled`` model.
    """
    if getattr(arrivals, "family", None) == "water-year-coupled":
        raise ValueError(
            f"{where} refuses the water-year-coupled count law: its link 1 - G(1 - S) slices a per-event survival "
            "by the reference-scale depth classes, which is exact only when the response is that depth itself. A "
            "flow needs the water-year-conditional class survivals (WaterYearCoupledArrivals."
            "annual_aep_conditional); for the reference-scale rainfall use "
            "EnumeratedPairs(arrivals=..., reference_scale_response=True).")


def annualize(per_storm: Any, rate: float, arrivals: Any = None) -> np.ndarray:
    """Annualize per-storm exceedance probabilities: ``A = -expm1(-lambda min(s, 1))``, or ``1 - G(1 - s)``.

    Parameters
    ----------
    per_storm : array_like
        Per-storm exceedance probabilities (the assembled mass may sit a few ulps past 1; it is clamped).
    rate : float
        The annualizing rate (positive, finite).
    arrivals : arrival model, optional
        The count law (``stochastics.transposition.arrivals``) at mean ``rate``; None (or Poisson) is the Poisson
        link bit for bit. The water-year-coupled family is refused (its link holds only for the reference-scale
        depth).

    Returns
    -------
    numpy.ndarray
        The annual exceedance probabilities (``PoissonGpdMapping.AnnualExceedanceProbability``).

    Raises
    ------
    ValueError
        For a water-year-coupled ``arrivals``.

    Examples
    --------
    >>> annualize([0.5], 2.0).tolist()
    [0.6321205588285577]
    """
    _refuse_coupled(arrivals, "annualize")
    s = np.asarray(per_storm, dtype=np.float64)
    if arrivals is not None and not arrivals.is_poisson:
        return np.asarray(arrivals.with_mean(rate).annual_aep(np.minimum(s, 1.0)), dtype=np.float64)
    return annual_exceedance_probabilities(rate, np.minimum(s, 1.0))


def annualize_standard_error(per_storm: Any, standard_error: Any, rate: float, arrivals: Any = None) -> np.ndarray:
    """Carry per-storm standard errors through the link: ``lambda exp(-lambda s) SE_s``, or ``G'(1 - s) SE_s``.

    Parameters
    ----------
    per_storm : array_like
        Per-storm exceedance probabilities (clamped at 1).
    standard_error : array_like
        Their standard errors; NaN passes through.
    rate : float
        The annualizing rate.
    arrivals : arrival model, optional
        The count law at mean ``rate``; None (or Poisson) is the Poisson link bit for bit. The water-year-coupled
        family is refused, as in ``annualize``.

    Returns
    -------
    numpy.ndarray
        The annual standard errors (``PoissonGpdMapping.AnnualAepStandardError``).

    Raises
    ------
    ValueError
        For a water-year-coupled ``arrivals``.
    """
    _refuse_coupled(arrivals, "annualize_standard_error")
    if np.shape(per_storm) != np.shape(standard_error):
        raise ValueError("per_storm and standard_error must have the same shape.")
    s = np.asarray(per_storm, dtype=np.float64).ravel()
    se = np.asarray(standard_error, dtype=np.float64).ravel()
    if arrivals is not None and not arrivals.is_poisson:
        return np.asarray(arrivals.with_mean(rate).aep_standard_error(np.minimum(s, 1.0), se), dtype=np.float64)
    return np.array([math.nan if math.isnan(e) else annual_aep_standard_error(rate, min(float(p), 1.0), float(e))
                     for p, e in zip(s, se)], dtype=np.float64)


def aep_flags(prepared: survival.Prepared, query: np.ndarray) -> np.ndarray:
    """Return the flag bits of level reads at query probabilities on a prepared kernel.

    Parameters
    ----------
    prepared : stochastics.postprocess.survival.Prepared
        The kernel.
    query : numpy.ndarray
        The probabilities the level read used (on the kernel's own axis).

    Returns
    -------
    numpy.ndarray
        The int32 flags: below support above the largest position, at the ceiling at or below the smallest,
        the atom above its threshold, and clamped interpolation beyond the last position below the
        ``1 - 1e-16`` clamp when a position was clamped.
    """
    flags = np.zeros(query.size, dtype=np.int32)
    if not prepared.has_level_curve:
        return flags
    positions = prepared.support_positions
    flags[query > positions[-1]] |= errors.FLAG_BELOW_SUPPORT
    flags[query <= positions[0]] |= errors.FLAG_AT_CEILING
    if prepared.floor_is_atom:
        flags[query > prepared.floor_exceedance] |= errors.FLAG_ATOM
    clamped = positions >= _POSITION_CAP
    if bool(clamped.any()):
        # Reads beyond the last unclamped position interpolate toward a clamped end point.
        unclamped = positions[~clamped]
        flags[query > (unclamped[-1] if unclamped.size else 0.0)] |= errors.FLAG_CLAMPED_INTERPOLATION
    return flags


def simulation_effective_years(probability: Any, standard_error: Any) -> np.ndarray:
    """Return the simulation effective years ``P (1 - P) / SE^2`` of an annual exceedance estimate.

    The number of independent synthetic years whose plain annual Monte Carlo estimate would have the same
    standard error: the precision of the simulation, never catalog information and never an equivalent record
    length.

    Parameters
    ----------
    probability : array_like
        The annual exceedance probabilities.
    standard_error : array_like
        Their Monte Carlo standard errors.

    Returns
    -------
    numpy.ndarray
        The effective years; NaN where the probability is not strictly between 0 and 1 or the standard error is
        not finite and positive.

    Examples
    --------
    >>> simulation_effective_years([0.7, 0.0], [0.03 ** 0.5, 0.1]).round(12).tolist()
    [7.0, nan]
    """
    p = np.asarray(probability, dtype=np.float64)
    se = np.asarray(standard_error, dtype=np.float64)
    valid = (p > 0.0) & (p < 1.0) & np.isfinite(se) & (se > 0.0)
    safe = np.where(valid, se, 1.0)
    # The error is squared at a power-of-two scale, which is exact, so the square neither underflows nor overflows
    # and an ordinary result keeps its bits.
    exponent = np.frexp(safe)[1]
    scaled = np.ldexp(safe, -exponent)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        years = np.ldexp(p * (1.0 - p) / (scaled * scaled), -2 * exponent)
    return np.where(valid, years, math.nan)


@dataclass(frozen=True)
class StratifiedAnnual:
    """The stratified measure: weighted events in strata, read by the total-probability theorem.

    With an annualizing rate the per-storm survival is mapped to annual AEPs through the Poisson link and the
    level at an annual AEP is read at its per-storm probability (``per_storm_grid``), as the
    storm-transposition simulation does; without one the stratified weights already integrate the annual curve
    (the rainfall- and volume-frequency simulations). Read by the identity link with standard errors, the curve also
    carries the simulation effective years ``P (1 - P) / SE^2`` at each level (``simulation_effective_years``).

    Parameters
    ----------
    missing_event_policy : {"renormalize_within_bin", "treat_as_non_exceeding"}, optional
        How missing values are treated.
    is_logarithmic : bool, default False
        Interpolate levels in log space (a logarithmic level grid).
    standard_errors : bool, default True
        Report the stratified standard errors; False writes NaN.
    weighted_errors : bool or {"self-normalized"}, default False
        Estimate each stratum's variance from its rows' sample variance, which covers unequal row weights within a
        stratum (the parametric parent strata under a conditional pattern proposal, whose rows multiply the
        quadrature weight by a pattern likelihood ratio); ``"self-normalized"`` linearizes the ratio of strata whose
        rows were self-normalized to the stratum mass (a site-mixture fixed quota); False uses the binomial form of
        equal weights (``stochastics.postprocess.survival.standard_errors_at``).
    arrivals : arrival model, optional
        The count law of the link (exact for per-event-independent responses); None is Poisson at the same rate.
        The water-year-coupled family is refused: the response of this measure is any per-event value, and the
        coupled link holds only for the reference-scale depth.

    Raises
    ------
    ValueError
        If the policy or the error form is unknown, or ``arrivals`` is water-year-coupled.
    """

    missing_event_policy: str = "renormalize_within_bin"
    is_logarithmic: bool = False
    standard_errors: bool = True
    weighted_errors: bool | str = False
    arrivals: Any = None
    name: str = field(default="stratified-annual", init=False)

    def __post_init__(self) -> None:
        """Check the policy and the count law."""
        if self.missing_event_policy not in survival.MISSING_EVENT_POLICIES:
            raise ValueError(f"missing_event_policy must be one of {survival.MISSING_EVENT_POLICIES}; got "
                             f"{self.missing_event_policy!r}.")
        if self.weighted_errors not in (False, True, "self-normalized"):
            raise ValueError(f"weighted_errors must be False, True or 'self-normalized'; got {self.weighted_errors!r}.")
        _refuse_coupled(self.arrivals, "StratifiedAnnual")

    def prepare(self, values: Any, weights: Any, bins: Any, channels: Any = None) -> survival.Prepared:
        """Build the survival kernel of one realization of one target.

        Parameters
        ----------
        values, weights, bins, channels : array_like
            The per-event arrays in event order (``stochastics.postprocess.survival.prepare``).

        Returns
        -------
        stochastics.postprocess.survival.Prepared
            The kernel.
        """
        return survival.prepare(values, weights, bins, channels, self.missing_event_policy)

    def read(self, prepared: survival.Prepared, levels: Any, aeps: Any, rate: float = math.nan, *,
             event_errors: np.ndarray | None = None) -> RealizationCurve:
        """Read a prepared kernel at the grids.

        Parameters
        ----------
        prepared : stochastics.postprocess.survival.Prepared
            The kernel.
        levels : array_like
            The level grid.
        aeps : array_like
            The annual AEP grid (any order).
        rate : float, optional
            The annualizing rate; NaN (the default) for the identity link.
        event_errors : numpy.ndarray, optional
            Event-scale standard errors for a joint parent and conditional pattern proposal.

        Returns
        -------
        RealizationCurve
            The curve.
        """
        level_grid = np.asarray(levels, dtype=np.float64)
        aep_grid = np.asarray(aeps, dtype=np.float64)
        s = survival.exceedance_at(prepared, level_grid)
        if not self.standard_errors:
            se = np.full(level_grid.size, math.nan)
        elif event_errors is not None:
            se = event_errors
        else:
            se = survival.standard_errors_at(prepared, level_grid, self.weighted_errors)
        linked = math.isfinite(rate)
        model = self.arrivals if self.arrivals is not None and not self.arrivals.is_poisson else None
        if linked and rate == 0.0:
            # A zero-rate realization (a catalog replicate that drew no storm-bearing year) holds no events: AEP 0
            # at every level, exactly, and no level at any AEP.
            nothing = np.full(aep_grid.size, math.nan)
            return RealizationCurve(levels=level_grid, aeps=aep_grid, aep_at_level=np.zeros(level_grid.size),
                                    standard_error=np.zeros(level_grid.size),
                                    ess_event=np.zeros(level_grid.size), level_at_aep=nothing,
                                    flags=np.zeros(aep_grid.size, dtype=np.int32),
                                    unaccounted_mass=prepared.unaccounted_mass,
                                    non_exceeding_mass=prepared.non_exceeding_mass, rate=0.0, prepared=prepared,
                                    query=np.zeros(aep_grid.size))
        if linked and model is not None:
            aep = annualize(s, rate, model)
            se = annualize_standard_error(s, se, rate, model)
            query = np.minimum(np.asarray(model.with_mean(rate).per_event_exceedance(aep_grid), dtype=np.float64),
                               np.nextafter(1.0, 0.0))
        elif linked:
            aep = annualize(s, rate)
            se = annualize_standard_error(s, se, rate)
            query = grids.per_storm_grid(aep_grid, rate)
        else:
            aep = s
            query = aep_grid
        level = survival.levels_at(prepared, query, self.is_logarithmic)
        # The identity link (the rainfall- and volume-frequency designs) reports the simulation effective years.
        ess_annual = simulation_effective_years(aep, se) if not linked and self.standard_errors else None
        return RealizationCurve(levels=level_grid, aeps=aep_grid, aep_at_level=aep, standard_error=se,
                                ess_event=survival.tail_effective_sample_size(prepared, level_grid),
                                level_at_aep=level, flags=aep_flags(prepared, query),
                                unaccounted_mass=prepared.unaccounted_mass,
                                non_exceeding_mass=prepared.non_exceeding_mass, rate=float(rate),
                                prepared=prepared, query=query, ess_annual=ess_annual)

    def curve(self, values: Any, weights: Any, bins: Any, channels: Any, levels: Any, aeps: Any,
              rate: float = math.nan) -> RealizationCurve:
        """Assemble and read one realization of one target.

        Parameters
        ----------
        values, weights, bins, channels : array_like
            The per-event arrays in event order.
        levels : array_like
            The level grid.
        aeps : array_like
            The annual AEP grid.
        rate : float, optional
            The annualizing rate (NaN for the identity link).

        Returns
        -------
        RealizationCurve
            The curve.
        """
        return self.read(self.prepare(values, weights, bins, channels), levels, aeps, rate)


def weighted_plotting_positions(weights: Any, alpha: float) -> np.ndarray:
    """Return weighted plotting positions ``F_i = (c_i - alpha w_i) / (W + (1 - 2 alpha) w_bar)``.

    For values sorted ascending with weights ``w_i`` (``c_i`` the cumulative weight through ``i``, ``W`` the
    total, ``w_bar = W / n``). Equal weights give ``(i - alpha) / (n + 1 - 2 alpha)``. Evaluated by RMC.Numerics
    ``PlottingPositions.Function(weights, alpha)`` (sequential cumulative and total weights); unit weights give
    its unweighted positions bit for bit.

    Parameters
    ----------
    weights : array_like
        The weights of the sorted values (finite, non-negative, positive finite total).
    alpha : float
        The plotting-position constant in [0, 0.5] (0 Weibull 1939, 0.44 Gringorten 1963, 0.5 Hazen 1914; reviewed
        by Cunnane 1978, Journal of Hydrology 37(3-4), 205-222, doi:10.1016/0022-1694(78)90017-3). The last position
        stays at or below one for every weight vector only when ``alpha <= 0.5``; above one half, a last weight
        below the mean would place it above one.

    Returns
    -------
    numpy.ndarray
        The non-exceedance positions, non-decreasing in [0, 1]: the first is zero only for a zero first weight,
        and the last is one only at ``alpha = 0.5`` with a zero last weight.

    Raises
    ------
    ValueError
        If a weight is negative or not finite, the total is not positive and finite, or ``alpha`` lies outside
        [0, 0.5].

    Examples
    --------
    >>> weighted_plotting_positions([1.0, 1.0, 1.0], 0.0).tolist()
    [0.25, 0.5, 0.75]
    """
    w = np.asarray(weights, dtype=np.float64)
    if bool(np.any(~np.isfinite(w) | (w < 0.0))):
        raise ValueError("Weights must be finite and non-negative.")
    if w.size == 0 or not float(w.max(initial=0.0)) > 0.0:
        raise ValueError("The weights must have a positive total.")
    if not 0.0 <= float(alpha) <= 0.5:
        raise ValueError(f"alpha must lie in [0, 0.5]; got {alpha!r}.")
    with net_errors():
        return numerics_weighted_positions(w, float(alpha))


@dataclass(frozen=True)
class AnnualMaximum:
    """The annual-maximum measure: one maximum per synthetic year, read by plotting positions.

    Naive Monte Carlo (equal year weights) reads AEP at a level as the strict fraction of years exceeding it
    and the level at an AEP through ``EmpiricalDistribution(sample, PlottingPostionType)`` (the analyzer's
    annual-maximum read). Under importance sampling the AEP at a level is
    ``stochastics.sampling.annual.estimate_exceedance`` (ordinary by default, the self-normalized value
    beside it) and the level at an AEP inverts the self-normalized weighted plotting positions.

    Parameters
    ----------
    positions : {"weibull", "hazen", "gringorten"}, optional
        The plotting positions; default Weibull.
    normalization : {"ordinary", "self-normalized"}, optional
        Which importance-sampling AEP estimate is the curve's value (the other is reported beside it).
    inversion : {"plotting-position", "order-statistic"}, optional
        The interpolated plotting-position read (default) or the unweighted raw order statistic
        ``sorted[ceil((1 - AEP) n) - 1]``.

    Raises
    ------
    ValueError
        If an option is unknown.
    """

    positions: str = "weibull"
    normalization: str = "ordinary"
    inversion: str = "plotting-position"
    name: str = field(default="annual-maximum", init=False)

    def __post_init__(self) -> None:
        """Check the options."""
        if self.positions not in PLOTTING_POSITIONS:
            raise ValueError(f"positions must be one of {tuple(PLOTTING_POSITIONS)}; got {self.positions!r}.")
        if self.normalization not in ("ordinary", "self-normalized"):
            raise ValueError(f"normalization must be 'ordinary' or 'self-normalized'; got {self.normalization!r}.")
        if self.inversion not in ("plotting-position", "order-statistic"):
            raise ValueError(f"inversion must be 'plotting-position' or 'order-statistic'; got "
                             f"{self.inversion!r}.")

    def curve(self, year_maxima: Any, levels: Any, aeps: Any, *, year_log_weights: Any = None) -> RealizationCurve:
        """Read the annual-maximum curve of one realization of one target.

        Parameters
        ----------
        year_maxima : array_like
            The maximum of every synthetic year over its routed events, at least three years; ``-inf`` for a year
            without one (exceeding no level; its level read is ``min(0, smallest finite maximum)``, the
            documented 0 on non-negative responses).
        levels : array_like
            The level grid.
        aeps : array_like
            The AEP grid, each in (0, 1).
        year_log_weights : array_like, optional
            The year log likelihood ratios; None (or all zero) is naive Monte Carlo.

        Returns
        -------
        RealizationCurve
            The curve; ``standard_error`` is the binomial ``sqrt(p (1 - p) / (n - 1))`` under naive Monte Carlo and
            the ordinary or self-normalized importance-sampling error otherwise; ``ess_event`` is the year
            effective sample size of the exceeding years.

        Raises
        ------
        ValueError
            If fewer than three years are given, a maximum is NaN or ``+inf``, or an AEP is outside (0, 1).
        """
        maxima = np.asarray(year_maxima, dtype=np.float64)
        level_grid = np.asarray(levels, dtype=np.float64)
        aep_grid = np.asarray(aeps, dtype=np.float64)
        n = maxima.size
        if n < 3:
            raise ValueError(f"The annual-maximum read needs at least three years; got {n}.")
        if bool(np.any(np.isnan(maxima) | (maxima == np.inf))):
            raise ValueError("Year maxima must be finite, or -inf for a year without a routed event.")
        if aep_grid.size and not bool(np.all((aep_grid > 0.0) & (aep_grid < 1.0))):
            raise ValueError("AEPs must lie in the open interval (0, 1).")
        logs = np.zeros(n) if year_log_weights is None else np.asarray(year_log_weights, dtype=np.float64)
        if logs.shape != maxima.shape or bool(np.any(np.isnan(logs))):
            raise ValueError("year_log_weights must hold one log weight per year.")
        exceeding, maxima = _empty_years(maxima, level_grid)
        alpha = PLOTTING_POSITIONS[self.positions]
        order = np.argsort(maxima, kind="stable")
        sorted_maxima = maxima[order]
        naive = not bool(np.any(logs != 0.0))
        exceed = exceeding[:, None] > level_grid[None, :]
        if naive:
            prepared = survival.prepare(maxima, np.full(n, 1.0 / n), np.zeros(n, dtype=np.int64))
            counted = prepared if exceeding is maxima else survival.prepare(exceeding, np.full(n, 1.0 / n),
                                                                             np.zeros(n, dtype=np.int64))
            aep = survival.exceedance_at(counted, level_grid)
            se = np.sqrt(np.clip(aep * (1.0 - aep), 0.0, None) / (n - 1))
            ess = exceed.sum(axis=0).astype(np.float64)
            distribution = Empirical.from_sample(maxima, self.positions)
            if self.inversion == "order-statistic":
                def reader(query: np.ndarray) -> np.ndarray:
                    """The raw order statistic at annual AEPs."""
                    return self._order_statistic(sorted_maxima, query)
            else:
                def reader(query: np.ndarray) -> np.ndarray:
                    """The plotting-position level at annual AEPs."""
                    return np.asarray(distribution.inverse_cdf(1.0 - query), dtype=np.float64)
            f = plotting_positions(n, alpha)
        else:
            relative = np.exp(logs - logs.max())
            prepared = survival.prepare(maxima, relative / relative.sum(), np.zeros(n, dtype=np.int64))
            # The AEP at a level is the package's annual importance-sampling estimator, called as is.
            aep, se, alternative = _year_estimates(exceeding, logs, level_grid, self.normalization == "ordinary")
            weights = relative
            ess = np.array([errors.kish_effective_sample_size(weights[exceed[:, j]]) for j in range(level_grid.size)])
            f = weighted_plotting_positions(weights[order], alpha)
            # Survival orientation: values ascending, exceedance 1 - F descending, read at the AEP itself.
            table = OrderedPairedData(sorted_maxima, 1.0 - f, strict_x=False, x_order=SortOrder.ASCENDING,
                                      strict_y=False, y_order=SortOrder.DESCENDING)
            distribution = Empirical.from_paired_data(table)
            if self.inversion == "order-statistic":
                def reader(query: np.ndarray) -> np.ndarray:
                    """The raw order statistic at annual AEPs."""
                    return self._order_statistic(sorted_maxima, query)
            else:
                def reader(query: np.ndarray) -> np.ndarray:
                    """The weighted plotting-position level at annual AEPs."""
                    return np.asarray(table.get_x_from_y(query, x_transform=Transform.NONE,
                                                         y_transform=Transform.NORMAL_Z), dtype=np.float64)
        level = reader(aep_grid)
        if naive:
            alternative = None
        flags = np.zeros(aep_grid.size, dtype=np.int32)
        flags[aep_grid >= 1.0 - f[0]] |= errors.FLAG_BELOW_SUPPORT
        flags[aep_grid <= 1.0 - f[-1]] |= errors.FLAG_AT_CEILING
        return RealizationCurve(levels=level_grid, aeps=aep_grid, aep_at_level=np.asarray(aep, dtype=np.float64),
                                standard_error=np.asarray(se, dtype=np.float64), ess_event=ess, level_at_aep=level,
                                flags=flags, unaccounted_mass=0.0, non_exceeding_mass=0.0, prepared=prepared,
                                query=aep_grid, aep_at_level_alternative=alternative, level_reader=reader,
                                distribution=distribution)

    @staticmethod
    def _order_statistic(sorted_maxima: np.ndarray, aeps: np.ndarray) -> np.ndarray:
        """Return ``sorted[ceil((1 - AEP) n) - 1]`` clamped to the sample, in exact arithmetic.

        ``ceil((1 - a) n) = n - floor(a n)``. An AEP that is the double nearest ``k / n`` (``k / n`` as IEEE
        division gives it) reads as exactly ``k / n``, so ``a = k / n`` takes the ``(n - k)``-th smallest maximum;
        any other AEP takes ``floor(a n)`` of its exact binary value.
        """
        n = sorted_maxima.size
        counts = np.empty(np.size(aeps), dtype=np.int64)
        for i, a in enumerate(np.asarray(aeps, dtype=np.float64).ravel().tolist()):
            if not math.isfinite(a):
                counts[i] = 0 if math.isnan(a) or a < 0.0 else n
                continue
            k = round(a * n)
            counts[i] = k if k / n == a else math.floor(Fraction(a) * n)
        index = np.clip(n - counts - 1, 0, n - 1)
        return sorted_maxima[index]


def _empty_years(maxima: np.ndarray, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the year maxima for the exceedance count and for the level read.

    A year without a routed event (``-inf``) exceeds no level: the exceedance count reads it at a finite value
    just below every level and every finite maximum (``nextafter`` towards ``-inf``), which leaves the strict
    exceedance indicator at every level of the grid unchanged. The level read places it at
    ``floor = min(0, smallest finite maximum)``, 0 when every response is non-negative (the documented empty-year
    maximum), so the level read stays monotone. Without such a year both are the maxima themselves.
    """
    empty = np.isneginf(maxima)
    if not bool(empty.any()):
        return maxima, maxima
    finite = maxima[~empty]
    floor = min(0.0, float(finite.min())) if finite.size else 0.0
    low = float(np.nextafter(min(floor, float(levels.min(initial=floor))), -np.inf))
    return np.where(empty, low, maxima), np.where(empty, floor, maxima)


def _representable(logs: np.ndarray) -> bool:
    """Whether the ordinary year weights ``exp(log W)`` and their sum are finite and the sum positive."""
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(logs)
        total = weights.sum()
    return bool(np.all(np.isfinite(weights))) and math.isfinite(total) and total > 0.0


def _year_estimates(maxima: np.ndarray, logs: np.ndarray, levels: np.ndarray,
                    ordinary: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the chosen annual importance-sampling estimate, its standard error and the other estimate.

    The ordinary estimator needs the year weights themselves and refuses unrepresentable ones (ValueError). The
    self-normalized estimator is scale-free and is read at any log-weight scale; when the ordinary weights are
    not representable the ordinary alternative is summed in log space over the exceeding years only.
    """
    if maxima.size == 0:
        raise ValueError("The annual read holds no synthetic year: every year holds a missing response, which the "
                         "'renormalize_within_bin' policy drops. Supply the missing responses, or read them as "
                         "non-exceeding ('treat_as_non_exceeding').")
    relative = np.exp(logs - logs.max())
    if ordinary or _representable(logs):
        estimate = estimate_exceedance({"maximum": maxima, "log_weight": logs}, levels)
        if ordinary:
            return estimate["ordinary_is"], estimate["standard_error"], estimate["self_normalized_is"]
        _, se_self = errors.importance_sampling_standard_errors(maxima, relative, levels)
        return estimate["self_normalized_is"], se_self, estimate["ordinary_is"]
    years = {"maximum": maxima, "log_weight": logs}
    aep = self_normalized_exceedance(years, levels)
    _, se_self = errors.importance_sampling_standard_errors(maxima, relative, levels)
    # Only hits determine the scale of this numerator. A large miss can erase every relative hit.
    with np.errstate(over="ignore", under="ignore"):
        alternative = np.array([np.exp(np.logaddexp.reduce(logs[maxima > x]) - math.log(maxima.size))
                                for x in levels])
    return aep, se_self, alternative


@dataclass(frozen=True)
class PoissonEvents:
    """The independent-event measure: Poisson synthetic years of importance-sampled events.

    Each synthetic year's weight is ``W_y = exp(sum of its events' log likelihood ratios)`` (an empty year
    weighs one and exceeds no level). The AEP at a level is ``stochastics.sampling.annual.estimate_exceedance``: the
    ordinary estimator ``(1/N) sum_y W_y 1(M_y > x)`` or the self-normalized ``sum_y W_y 1(M_y > x) / sum_y W_y``
    (the other reported beside it), with the standard errors of equation (5.2). The level at an AEP inverts the
    survival kernel over the years at weights ``W_y / N`` (ordinary) or ``W_y / sum W`` (self-normalized) in
    one stratum, read in Z space; ordinary positions can pass 1 on a poor proposal, where the
    ``1 - 1e-16`` clamp applies and the clamped-interpolation flag is raised.

    Parameters
    ----------
    normalization : {"ordinary", "self-normalized"}, optional
        Which estimator is the curve's value.
    is_logarithmic : bool, default False
        Interpolate levels in log space.
    proposal_arrivals : arrival model, optional
        The count law the synthetic years were drawn under (None: the target's).
    target_arrivals : arrival model, optional
        The count law of the target (None: the proposal's). A mismatch is refused: count-law importance sampling
        is unusable, and only the marks may be reweighted.

    Raises
    ------
    ValueError
        If the normalization is unknown or the proposal and target count laws differ.
    """

    normalization: str = "ordinary"
    is_logarithmic: bool = False
    proposal_arrivals: Any = None
    target_arrivals: Any = None
    name: str = field(default="poisson-events", init=False)

    def __post_init__(self) -> None:
        """Check the normalization and refuse a count-law mismatch."""
        if self.normalization not in ("ordinary", "self-normalized"):
            raise ValueError(f"normalization must be 'ordinary' or 'self-normalized'; got {self.normalization!r}.")
        require_same_count_law(self.proposal_arrivals, self.target_arrivals)

    def curve(self, year_maxima: Any, year_log_weights: Any, levels: Any, aeps: Any) -> RealizationCurve:
        """Read one realization of one target from its synthetic years.

        Parameters
        ----------
        year_maxima : array_like
            The maximum of every synthetic year over its routed events, finite (any sign), at least two; ``-inf``
            for a year without one (exceeding no level; its level read is ``min(0, smallest finite maximum)``,
            the documented 0 on non-negative responses).
        year_log_weights : array_like
            The year log likelihood ratios (0 for an empty year).
        levels : array_like
            The level grid (finite, any sign).
        aeps : array_like
            The AEP grid, each in (0, 1).

        Returns
        -------
        RealizationCurve
            The curve, with the other normalization's AEP in ``aep_at_level_alternative`` and the Kish year
            effective sample size of the exceeding years in ``ess_event``.
        """
        maxima = np.asarray(year_maxima, dtype=np.float64)
        logs = np.asarray(year_log_weights, dtype=np.float64)
        level_grid = np.asarray(levels, dtype=np.float64)
        aep_grid = np.asarray(aeps, dtype=np.float64)
        ordinary = self.normalization == "ordinary"
        exceeding, maxima = _empty_years(maxima, level_grid)
        aep, se, alternative = _year_estimates(exceeding, logs, level_grid, ordinary)
        relative = np.exp(logs - logs.max())
        weights = np.exp(logs) / maxima.size if ordinary else relative / relative.sum()
        prepared = survival.prepare(maxima, weights, np.zeros(maxima.size, dtype=np.int64))
        level = survival.levels_at(prepared, aep_grid, self.is_logarithmic)
        exceed = exceeding[:, None] > level_grid[None, :]
        ess = np.array([errors.kish_effective_sample_size(relative[exceed[:, j]]) for j in range(level_grid.size)])
        return RealizationCurve(levels=level_grid, aeps=aep_grid, aep_at_level=np.asarray(aep, dtype=np.float64),
                                standard_error=np.asarray(se, dtype=np.float64), ess_event=ess, level_at_aep=level,
                                flags=aep_flags(prepared, aep_grid), unaccounted_mass=0.0, non_exceeding_mass=0.0,
                                prepared=prepared, query=aep_grid, aep_at_level_alternative=alternative)


@dataclass(frozen=True)
class EnumeratedPairs:
    """The enumerated measure: storm-placement pairs with exact masses, annualized by the Poisson link.

    The pairs' responses and masses form ``stochastics.uncertainty.exact_curve.ExactRainfallMeasure`` (sorted in
    the order .NET's ``Array.Sort`` leaves ties, tails by compensated addition): the AEP at a level is
    ``1 - exp(-lambda S(x))`` under the strict or inclusive convention, and the level at an AEP is the atom
    (generalized) inverse ``inf{x : AEP(x) <= p}``, without interpolation and without the ``1 - p`` round trip.
    The curve is exact for the table, so its standard error is zero.

    Parameters
    ----------
    convention : {"strict", "inclusive"}, optional
        The exceedance convention of the AEP at a level.
    arrivals : arrival model, optional
        The count law of the link (``1 - G(1 - S(x))``, exact for rainfall); None is Poisson at the same rate.
    reference_scale_response : bool, default False
        The declaration that the pair responses are the depths at the coupled model's reference scale (its
        ``reference_scale``), required for a water-year-coupled ``arrivals``, whose link is exact only for that
        depth.

    Raises
    ------
    ValueError
        If the convention is unknown, or ``arrivals`` is water-year-coupled without ``reference_scale_response``.
    """

    convention: str = "strict"
    arrivals: Any = None
    reference_scale_response: bool = False
    name: str = field(default="enumerated-pairs", init=False)
    inversion: str = field(default="atom", init=False)

    def __post_init__(self) -> None:
        """Check the convention and the count law."""
        if self.convention not in ("strict", "inclusive"):
            raise ValueError(f"convention must be 'strict' or 'inclusive'; got {self.convention!r}.")
        if not self.reference_scale_response:
            _refuse_coupled(self.arrivals, "EnumeratedPairs without reference_scale_response=True")

    def measure(self, values: Any, weights: Any, rate: float) -> ExactRainfallMeasure:
        """Build the exact measure of the pairs.

        Parameters
        ----------
        values : array_like
            The pair responses (finite, non-negative).
        weights : array_like
            The pair masses (finite, non-negative).
        rate : float
            The annualizing rate.

        Returns
        -------
        stochastics.uncertainty.exact_curve.ExactRainfallMeasure
            The measure.

        Raises
        ------
        ValueError
            If a response is missing, negative or not finite, a mass is negative, or the rate is not finite.
        """
        v = np.asarray(values, dtype=np.float64).ravel()
        w = np.asarray(weights, dtype=np.float64).ravel()
        if v.size != w.size:
            raise ValueError("values and weights must have the same length.")
        if not bool(np.all(np.isfinite(v) & (v >= 0.0))):
            raise ValueError("The enumerated measure needs every pair's response, finite and non-negative.")
        if not bool(np.all(np.isfinite(w) & (w >= 0.0))):
            raise ValueError("Pair masses must be finite and non-negative.")
        if not math.isfinite(rate) or rate < 0.0:
            raise ValueError(f"The annualizing rate must be finite and non-negative; got {rate!r}.")
        sorted_values, sorted_weights = sort_with_items(v, w)
        return ExactRainfallMeasure(sorted_values, sorted_weights, rate)

    def read(self, exact: ExactRainfallMeasure, levels: Any, aeps: Any) -> RealizationCurve:
        """Read an exact measure at the grids.

        Parameters
        ----------
        exact : stochastics.uncertainty.exact_curve.ExactRainfallMeasure
            The measure.
        levels : array_like
            The level grid (non-negative).
        aeps : array_like
            The AEP grid, each in [0, 1].

        Returns
        -------
        RealizationCurve
            The curve: zero standard errors, the atom flag on every read, below support where the AEP reaches
            the empty-year mass and at the ceiling where the read returns the largest support value.
        """
        level_grid = np.asarray(levels, dtype=np.float64)
        aep_grid = np.asarray(aeps, dtype=np.float64)
        model = (None if self.arrivals is None or self.arrivals.is_poisson
                 else self.arrivals.with_mean(float(exact.rate)))
        if model is None:
            aep = np.array([exact.annual_exceedance_probability(float(x), self.convention) for x in level_grid])
            level = np.array([exact.annual_quantile(float(a)) for a in aep_grid])
            empty = exact.annual_exceedance_probability(0.0)
        else:
            # The link is monotone, so the generalized inverse reads the event quantile at the inverted survival.
            aep = np.array([float(model.annual_aep(min(exact.survival(float(x), self.convention), 1.0)))
                            for x in level_grid])
            level = np.array([exact.event_quantile(min(float(model.per_event_exceedance(float(a))), 1.0))
                              if float(a) < model.max_annual_aep else 0.0 for a in aep_grid])
            empty = float(model.annual_aep(min(exact.survival(0.0), 1.0)))
        flags = np.full(aep_grid.size, errors.FLAG_ATOM, dtype=np.int32)
        flags[aep_grid >= empty] |= errors.FLAG_BELOW_SUPPORT
        if exact.support_depths.size:
            flags[level >= exact.maximum_depth] |= errors.FLAG_AT_CEILING
        return RealizationCurve(levels=level_grid, aeps=aep_grid, aep_at_level=aep,
                                standard_error=np.zeros(level_grid.size), ess_event=np.full(level_grid.size, math.inf),
                                level_at_aep=level, flags=flags, unaccounted_mass=0.0,
                                non_exceeding_mass=float(1.0 - exact.survival(0.0)), rate=float(exact.rate),
                                query=aep_grid)

    def curve(self, values: Any, weights: Any, rate: float, levels: Any, aeps: Any) -> RealizationCurve:
        """Build and read the exact measure of one realization of one target.

        Parameters
        ----------
        values, weights : array_like
            The pair responses and masses.
        rate : float
            The annualizing rate.
        levels, aeps : array_like
            The grids.

        Returns
        -------
        RealizationCurve
            The curve.
        """
        curve = self.read(self.measure(values, weights, rate), levels, aeps)
        # The pairs' survival kernel (in one stratum) encodes the realization for ensemble summaries.
        v = np.asarray(values, dtype=np.float64).ravel()
        kernel = survival.prepare(v, np.asarray(weights, dtype=np.float64).ravel(), np.zeros(v.size, dtype=np.int64))
        return replace(curve, prepared=kernel)


PLUGIN_BIAS_LIMIT = 0.05
"""The relative plug-in correction above which a water-year cell estimate is flagged (``errors.FLAG_PLUGIN_BIAS``)."""


@dataclass(frozen=True)
class WaterYearCells:
    """The water-year cell measure: events sampled inside enumerated record water years and their pseudo-years.

    The events of a recipe laid by ``stochastics.recipe.cells.lay_cells`` carry ``year_id = c M + k`` (water year
    ``c``, pseudo-year ``k`` of ``M``). Each pseudo-year is a cell of equal target mass, the pseudo-years of one
    water year form a Monte Carlo group, and the AEP at a level is ``stochastics.sampling.cells.estimate_cells``:
    ``sum_c m_c (1 - exp(-lambda P_c))`` under the Poisson law, ``sum_c m_c P_c`` under the annual law. For a
    fixed-quota recipe each stratum keeps its design mass even when the sampled likelihood ratios vary. An
    event's relative weight within it is ``weight * exp(log_weight)`` (self-normalized) or its ``raw_weight``
    (ordinary: the exact likelihood ratio); events outside every stratum (``stratum_id < 0``) form one stratum. An
    ``iid-event`` recipe (Poisson years, re-laid over the cells) is one stratum whose relative weights are
    ``exp(log_weight)``, the events' full likelihood ratios: its ``stratum_id`` names drawn bins, not quotas, and its
    ``weight`` repeats the ratio. The level at an AEP interpolates the curve linearly in the standard Normal quantile of the
    non-exceedance probability between the level-grid nodes. The standard error is the sampling error only; it
    carries no knowledge uncertainty.

    Parameters
    ----------
    pseudo_years : int, default 1
        The pseudo-years ``M`` of each water year.
    count_law : {"poisson", "annual"}, default "poisson"
        Poisson events a year, or one event a year.
    rate : float, optional
        The Poisson rate; the table's annualizing rate by default.
    normalization : {"self-normalized", "ordinary"}, default "self-normalized"
        The within-stratum estimator. ``ordinary`` reads exact likelihood ratios to each stratum's target law (mean
        one under the proposal): a fixed-quota recipe's ``raw_weight`` (for example the site mixture's ``p / q``; a
        table without it is refused) or an ``iid-event`` recipe's ``exp(log_weight)``; it is unbiased.
    stratum_masses : sequence of float, optional
        Target masses in ascending stratum order. Defaults to the recipe's design masses, falling back to
        summed event weights for arrays without design masses.
    allow_rate_override : bool, default False
        State that ``rate`` is meant to replace the recipe's Poisson rate on the same cell layout; without it a
        differing rate warns. The effective rate is recorded in the curve metadata.

    Raises
    ------
    ValueError
        If the pseudo-year count, count law or normalization is out of its domain.
    """

    pseudo_years: int = 1
    count_law: str = "poisson"
    rate: float | None = None
    normalization: str = "self-normalized"
    stratum_masses: tuple[float, ...] | None = None
    allow_rate_override: bool = False
    name: str = field(default="water-year-cells", init=False)

    def __post_init__(self) -> None:
        """Check the arguments."""
        if not isinstance(self.allow_rate_override, bool):
            raise ValueError("allow_rate_override must be a bool.")
        if isinstance(self.pseudo_years, bool) or int(self.pseudo_years) != self.pseudo_years or self.pseudo_years < 1:
            raise ValueError(f"pseudo_years must be a positive integer; got {self.pseudo_years!r}.")
        if self.count_law not in COUNT_LAWS:
            raise ValueError(f"count_law must be one of {COUNT_LAWS}; got {self.count_law!r}.")
        if self.normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {NORMALIZATIONS}; got {self.normalization!r}.")
        if self.rate is not None:
            if self.count_law == "annual":
                raise ValueError("rate is not used under the annual count law; leave it unset.")
            if not (math.isfinite(float(self.rate)) and float(self.rate) > 0.0):
                raise ValueError(f"rate must be finite and positive; got {self.rate!r}.")
        if self.stratum_masses is not None:
            masses = np.asarray(self.stratum_masses, dtype=np.float64)
            if masses.ndim != 1 or masses.size == 0 or not bool(np.all(np.isfinite(masses) & (masses >= 0.0))) \
                    or not float(masses.sum()) > 0.0:
                raise ValueError("stratum_masses must be finite non-negative masses with a positive sum; got "
                                 f"{self.stratum_masses!r}.")

    def _with_design_masses(self, strata: np.ndarray, mass: np.ndarray) -> WaterYearCells:
        """Use the declared mass once per stratum, including when resampling water years."""
        if self.stratum_masses is not None or not strata.size or np.all(np.isnan(mass)):
            return self
        _, first = np.unique(strata, return_index=True)
        return replace(self, stratum_masses=tuple(mass[first].tolist()))

    def inputs(self, weights: Any, log_weights: Any, strata: Any, cells: Any, cell_count: int, *,
               raw_weights: Any = None, weight_scope: str = "fixed-quota-event") -> dict[str, Any]:
        """Return the cell estimator's sampling inputs for one realization's events.

        Parameters
        ----------
        weights : array_like
            The events' weights.
        log_weights : array_like
            The events' log weights.
        strata : array_like
            The events' strata (all negative: one stratum).
        cells : array_like
            The events' pseudo-years, ``0 .. cell_count - 1``.
        cell_count : int
            The pseudo-years of the run (a multiple of ``pseudo_years``).
        raw_weights : array_like, optional
            The events' ``raw_weight`` (the ordinary estimator of a fixed-quota recipe needs them).
        weight_scope : str, default "fixed-quota-event"
            The recipe's weight scope: ``iid-event`` events are one stratum weighted by ``exp(log_weight)``.

        Returns
        -------
        dict
            ``cells``, ``strata``, ``weights``, ``stratum_masses``, ``cell_masses`` and ``groups``.

        Raises
        ------
        ValueError
            If the pseudo-year count is not a multiple of ``pseudo_years``, strata are partly assigned, the given
            stratum masses do not match the strata, or the ordinary estimator of a fixed-quota recipe has no raw
            weights.
        """
        from stochastics.sampling.cells import _relative_weights  # noqa: PLC0415

        if cell_count % self.pseudo_years:
            raise ValueError(f"{cell_count} pseudo-years do not divide into water years of {self.pseudo_years}.")
        weight = np.asarray(weights, dtype=np.float64)
        logs = np.asarray(log_weights, dtype=np.float64)
        labels = np.asarray(strata, dtype=np.int64)
        ordinary = self.normalization == "ordinary"
        if weight_scope == "iid-event":
            # Poisson-year events: their likelihood ratio is exp(log_weight) (weight repeats it), one stratum.
            index, masses = np.zeros(labels.size, dtype=np.int64), np.ones(1)
            relative = np.exp(logs) if ordinary else _relative_weights(logs, np.asarray(cells), index)
        else:
            if bool(np.all(labels < 0)):
                index, masses = np.zeros(labels.size, dtype=np.int64), np.ones(1)
            else:
                if bool(np.any(labels < 0)):
                    raise ValueError("Every event needs a stratum when any has one.")
                unique, index = np.unique(labels, return_inverse=True)
                if self.stratum_masses is not None:
                    if len(self.stratum_masses) != unique.size:
                        raise ValueError(f"{len(self.stratum_masses)} stratum_masses were given for {unique.size} "
                                         "strata.")
                    masses = np.asarray(self.stratum_masses, dtype=np.float64)
                else:
                    masses = np.bincount(index, weights=weight, minlength=unique.size)
                masses = masses / masses.sum()
            if ordinary:
                if raw_weights is None:
                    raise ValueError("The ordinary estimator reads exact likelihood ratios from the recipe's "
                                     "raw_weight; the table carries none.")
                relative = np.asarray(raw_weights, dtype=np.float64)
            else:
                relative = _relative_weights(logs, np.asarray(cells), index, weight)
        return {"cells": np.asarray(cells, dtype=np.int64), "strata": index.astype(np.int64), "weights": relative,
                "stratum_masses": masses, "cell_masses": np.full(cell_count, 1.0 / cell_count),
                "groups": np.arange(cell_count, dtype=np.int64) // self.pseudo_years if self.pseudo_years > 1
                else None}

    def curve(self, values: Any, weights: Any, log_weights: Any, strata: Any, cells: Any, cell_count: int,
              levels: Any, aeps: Any, rate: float = math.nan, *, raw_weights: Any = None,
              weight_scope: str = "fixed-quota-event") -> RealizationCurve:
        """Read one realization of one target.

        Parameters
        ----------
        values : array_like
            The events' finite responses (a dry event's response is any value below every level).
        weights : array_like
            The events' weights.
        log_weights : array_like
            The events' log weights.
        strata : array_like
            The events' strata.
        cells : array_like
            The events' pseudo-years.
        cell_count : int
            The pseudo-years of the run.
        levels : array_like
            The level grid, ascending.
        aeps : array_like
            The AEP grid.
        rate : float, optional
            The table's annualizing rate (used when the measure has none; Poisson law only).
        raw_weights : array_like, optional
            The events' ``raw_weight`` (``inputs``).
        weight_scope : str, default "fixed-quota-event"
            The recipe's weight scope (``inputs``).

        Returns
        -------
        RealizationCurve
            The curve, its sampling standard error, the effective sizes and the relative plug-in correction.

        Raises
        ------
        ValueError
            If the inputs are malformed or the Poisson law has no finite rate.
        """
        from stochastics.sampling.cells import estimate_cells  # noqa: PLC0415  (kept out of the import cycle)

        level_grid = np.asarray(levels, dtype=np.float64)
        aep_grid = np.asarray(aeps, dtype=np.float64)
        poisson = self.count_law == "poisson"
        chosen = (self.rate if self.rate is not None else rate) if poisson else None
        if poisson and (chosen is None or not math.isfinite(chosen)):
            raise ValueError("The Poisson cell measure needs a rate (the table's annualizing rate or the measure's).")
        estimate = estimate_cells(values=values, levels=level_grid, rate=chosen, count_law=self.count_law,
                                  normalization=self.normalization,
                                  **self.inputs(weights, log_weights, strata, cells, cell_count,
                                                raw_weights=raw_weights, weight_scope=weight_scope))
        level, flags = _invert_on_grid(level_grid, estimate.probability, aep_grid)
        return RealizationCurve(levels=level_grid, aeps=aep_grid, aep_at_level=estimate.probability,
                                standard_error=estimate.standard_error, ess_event=estimate.ess_event,
                                level_at_aep=level, flags=flags, unaccounted_mass=0.0, non_exceeding_mass=0.0,
                                rate=float(chosen) if poisson else math.nan, ess_annual=estimate.ess_annual,
                                relative_plugin_correction=estimate.relative_plugin_correction)


def _invert_on_grid(levels: np.ndarray, probability: np.ndarray, aeps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the level at each AEP (Normal-quantile interpolation between grid nodes) and its flags."""
    from pynumerics.distributions import Normal  # noqa: PLC0415

    standard = Normal(0.0, 1.0)
    inside = (probability > 0.0) & (probability < 1.0)
    level = np.full(aeps.size, math.nan)
    flags = np.zeros(aeps.size, dtype=np.int32)
    if not bool(inside.any()):
        flags[:] = errors.FLAG_BELOW_SUPPORT
        return level, flags
    nodes = np.flatnonzero(inside)
    # Evaluate -Phi^-1(AEP) without subtracting rare probabilities from one.
    z_nodes = -np.asarray(standard.inverse_cdf(probability[nodes]), dtype=np.float64)
    z_query = -np.asarray(standard.inverse_cdf(aeps), dtype=np.float64)
    order = np.argsort(z_nodes, kind="stable")
    z_sorted, level_sorted = z_nodes[order], levels[nodes][order]
    below = z_query < z_sorted[0]
    above = z_query > z_sorted[-1]
    within = ~below & ~above
    level[within] = np.interp(z_query[within], z_sorted, level_sorted)
    flags[below] |= errors.FLAG_BELOW_SUPPORT
    flags[above] |= errors.FLAG_AT_CEILING
    return level, flags


def _cell_law(table: Any) -> str:
    """Identify the annual link saved by a water-year design."""
    if table.weight_scope == "fixed-quota-annual" or table.design in ("rainfall-frequency", "volume-frequency"):
        return "annual"
    return "poisson"


def _validate_layout(table: Any, measure: object) -> None:
    """Prevent a scope-only read from replacing a recipe's water-year measure."""
    if table.cell_pseudo_years is None:
        return
    if not isinstance(measure, WaterYearCells):
        raise ValueError("The saved water-year layout requires WaterYearCells (CLI --measure auto).")
    if measure.pseudo_years != table.cell_pseudo_years:
        raise ValueError(f"The recipe is laid with {table.cell_pseudo_years} pseudo-years per water year, "
                         f"the measure reads {measure.pseudo_years}.")
    # Plain arrays can describe either count law without a recipe design.
    if (table.design or table.weight_scope in ("fixed-quota-annual", "iid-event")) \
            and measure.count_law != _cell_law(table):
        raise ValueError(f"The saved water-year layout requires count_law={_cell_law(table)!r}.")
    if measure.rate is not None and not measure.allow_rate_override:
        rates = table.realization_lambda if table.realization_lambda is not None else [table.lambda_basin]
        if any(math.isfinite(r) and r != measure.rate for r in rates):
            warnings.warn(f"The measure's rate {measure.rate!r} replaces the recipe's rate on the same cell layout; "
                          "pass allow_rate_override=True to state that this is intended.", UserWarning, stacklevel=3)


def from_weight_scope(weight_scope: str, **options: Any) -> StratifiedAnnual | AnnualMaximum | PoissonEvents:
    """Return the measure a recipe weight scope selects for a table without a cell layout.

    A scope cannot encode a water-year layout. Use WaterYearCells for a cell-laid recipe.

    Parameters
    ----------
    weight_scope : str
        ``"fixed-quota-event"`` and ``"fixed-quota-annual"`` (``StratifiedAnnual``; annual rows are read by its
        identity link), ``"iid-event"`` (``PoissonEvents``), or ``"annual-maximum"`` and ``"nominal-year"``
        (``AnnualMaximum``).
    **options
        Keyword options of the measure.

    Returns
    -------
    StratifiedAnnual or AnnualMaximum or PoissonEvents
        The measure.

    Raises
    ------
    ValueError
        If the scope is unknown, or is ``"fixed-aep-realization"`` (a single-quantile recipe has no sampling
        measure; ``stochastics.postprocess.distribution`` summarizes it).

    Examples
    --------
    >>> from_weight_scope("iid-event").name
    'poisson-events'
    """
    if weight_scope in ("fixed-quota-event", "fixed-quota-annual"):
        return StratifiedAnnual(**options)
    if weight_scope == "iid-event":
        return PoissonEvents(**options)
    if weight_scope in ("annual-maximum", "nominal-year"):
        return AnnualMaximum(**options)
    if weight_scope == "fixed-aep-realization":
        raise ValueError("Weight scope 'fixed-aep-realization' (a single-quantile recipe) has no sampling measure: "
                         "its events are realizations at one AEP, not a frequency curve's sample. Summarize them with "
                         "stochastics.postprocess.distribution (summarize_single_quantile).")
    raise ValueError(f"Unknown weight scope {weight_scope!r}.")


# ---------------------------------------------------------------------------------------------------------------------
# Conformance of a modeled record with an observed one: order statistics and recessions
# ---------------------------------------------------------------------------------------------------------------------


def order_statistic_log_ratios(modeled: Sequence[float], observed: Sequence[float], *,
                               max_aep: float = 0.5) -> np.ndarray:
    """Return ln(modeled_(i) / observed_(i)) for the ranks on the upper part of the frequency curve.

    Parameters
    ----------
    modeled, observed : sequence of float
        Annual maxima of the same water years (one value per year; the pairing by year is
        not used, only the two samples' order statistics). Values must be positive and
        finite; years where either is missing must already be removed.
    max_aep : float, default 0.5
        Ranks whose Weibull plotting position i/(n+1) is at most this exceedance probability
        are compared.

    Returns
    -------
    numpy.ndarray
        One log ratio per compared rank, largest values first; ``_(i)`` is the i-th largest
        value.

    Raises
    ------
    ValueError
        If the samples differ in length, hold a non-positive or non-finite value, or no rank
        is compared.

    Notes
    -----
    Comparing order statistics compares the two frequency curves at their plotting
    positions, which is what a stochastic event set is judged on, and does not require the
    model to reproduce each year's storm.

    Examples
    --------
    >>> order_statistic_log_ratios([2.0, 4.0, 1.0], [1.0, 2.0, 1.0]).round(6).tolist()
    [0.693147]
    """
    m = np.sort(np.asarray(modeled, dtype=np.float64))[::-1]
    o = np.sort(np.asarray(observed, dtype=np.float64))[::-1]
    if m.size != o.size:
        raise ValueError("modeled and observed must hold the same number of years.")
    if not (np.all(np.isfinite(m)) and np.all(np.isfinite(o)) and np.all(m > 0) and np.all(o > 0)):
        raise ValueError("Annual maxima must be positive and finite.")
    ranks = np.arange(1, m.size + 1) / (m.size + 1.0)
    keep = ranks <= max_aep
    if not np.any(keep):
        raise ValueError("No rank is at or below max_aep.")
    return np.log(m[keep] / o[keep])


def order_statistic_error(modeled: Sequence[float], observed: Sequence[float], *,
                          max_aep: float = 0.5) -> float:
    """Return the mean log ratio of modeled to observed order statistics on the upper curve.

    Parameters
    ----------
    modeled, observed : sequence of float
        Annual maxima of the same water years (see ``order_statistic_log_ratios``).
    max_aep : float, default 0.5
        Largest Weibull exceedance probability compared.

    Returns
    -------
    float
        The mean of ``order_statistic_log_ratios``; ``percent_error`` converts it.

    Raises
    ------
    ValueError
        As ``order_statistic_log_ratios``.
    """
    return float(np.mean(order_statistic_log_ratios(modeled, observed, max_aep=max_aep)))


def order_statistic_sse(modeled: Sequence[float], observed: Sequence[float], *,
                        max_aep: float = 0.5) -> float:
    """Return the sum of squared log ratios of modeled to observed order statistics on the upper curve.

    Parameters
    ----------
    modeled, observed : sequence of float
        Annual maxima of the same water years (see ``order_statistic_log_ratios``).
    max_aep : float, default 0.5
        Largest Weibull exceedance probability compared.

    Returns
    -------
    float
        Σ ln(modeled_(i)/observed_(i))² over the compared ranks: a least-squares measure on
        the right-hand tail of the frequency curve that frequent years do not enter.

    Raises
    ------
    ValueError
        As ``order_statistic_log_ratios``.
    """
    r = order_statistic_log_ratios(modeled, observed, max_aep=max_aep)
    return float(np.dot(r, r))


def percent_error(log_error: float) -> float:
    """Return the percent error ``100 (e^x - 1)`` of a log error.

    Parameters
    ----------
    log_error : float
        A mean log ratio.

    Returns
    -------
    float
        The percent error.

    Examples
    --------
    >>> round(percent_error(math.log(1.1)), 9)
    10.0
    """
    return 100.0 * math.expm1(log_error)


@dataclass(frozen=True)
class RecessionSegment:
    """One recession of a daily record: the peak day and the falling days after it.

    Parameters
    ----------
    start : int
        Index of the peak day in the record.
    flows : numpy.ndarray
        The peak day's flow followed by the recession's flows (all positive).
    """

    start: int
    flows: np.ndarray


def recession_segments(flows: Sequence[float], precipitation: Sequence[float] | None = None, *,
                       min_peak: float, max_rain: float = 0.05, min_days: int = 7,
                       rise_ratio: float = 2.0) -> list[RecessionSegment]:
    """Find the recessions of a daily record.

    Parameters
    ----------
    flows : sequence of float
        Daily mean flows; NaN where missing.
    precipitation : sequence of float, optional
        Daily basin-average precipitation on the same days (in [US] or mm [SI]); a recession
        ends on the first day with more than ``max_rain`` (the day's flow is not kept).
    min_peak : float
        Smallest peak flow that starts a recession.
    max_rain : float, default 0.05
        Largest daily precipitation inside a recession.
    min_days : int, default 7
        Fewest falling days after the peak.
    rise_ratio : float, default 2.0
        The peak must exceed the smallest flow of the five days before it by this factor, so
        that small bumps on a recession do not start a new one.

    Returns
    -------
    list of RecessionSegment
        The recessions in time order. A recession runs while the flow strictly falls and
        stays positive and finite.

    Raises
    ------
    ValueError
        If ``precipitation`` is given with a different shape from ``flows``.
    """
    q = np.asarray(flows, dtype=np.float64)
    p = None if precipitation is None else np.asarray(precipitation, dtype=np.float64)
    if p is not None and p.shape != q.shape:
        raise ValueError("precipitation must have one value per day of flows.")
    segments: list[RecessionSegment] = []
    i = 1
    n = q.size
    while i < n - 1:
        peak = q[i]
        if not (np.isfinite(peak) and peak >= min_peak and q[i - 1] < peak and peak >= q[i + 1]):
            i += 1
            continue
        before = q[max(0, i - 5):i]
        before = before[np.isfinite(before)]
        if before.size == 0 or peak < rise_ratio * before.min():
            i += 1
            continue
        j = i + 1
        while j < n and np.isfinite(q[j]) and 0 < q[j] < q[j - 1]:
            if p is not None and (not np.isfinite(p[j]) or p[j] > max_rain):
                break
            j += 1
        if j - i - 1 >= min_days:
            segments.append(RecessionSegment(i, q[i:j].copy()))
        i = max(j, i + 1)
    return segments
