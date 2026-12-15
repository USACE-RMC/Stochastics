"""The storm-transposition depth-frequency analyzer, its diagnostics and the ceiling predictors, in pure Python.

A Python implementation of ``StormTranspositionAnalyzer``, ``StormTranspositionAnalyzerResult``,
``CredibleRangeDiagnostics`` and ``CeilingPredictors`` of the ``StormTransposition``.
The analyzer binds a storm catalog and the watershed and transposition-domain geometry, samples
storms exposure-weighted within depth-rank strata and placements uniformly over each storm's
composed valid-placement set, and produces both frequency reads on one annual AEP grid: the
per-storm weighted read annualized under Poisson arrivals (``AEP = 1 - exp(-lambda_basin p)``)
through the total-probability assembler, and the synthetic-year annual-maximum (AMS) read assembled
from Weibull plotting positions, together with the credible-range diagnostics table (the geometric
hit probability and its return-period caps, the exact brute-force geometry ceiling ``C_geom`` with its
per-storm best placements, the empirical overlap diagnostic ``alpha(z)``, the exact Beta(1, n) ceiling
law and the flat-tail onset), and the predictor of the probability that SST improves on an observed
basin-average record (``predicted_improvement_aep`` over the exact per-storm fractions of
``improvement_exceedance_fractions``).

Every draw descends from the master seed through ``stochastics.random.derive_seed``: the
``"Storms"`` and ``"Placements"`` streams of the per-storm read (per stratum, per event, one storm
draw then one placement draw) and the ``"AnnualHitCounts"``, ``"AnnualStorms"`` and
``"AnnualPlacements"`` streams of the AMS read (every year's hit count first by inverse CDF from one
uniform, then a storm and a placement draw per hit in year order), each a ``MersenneTwister``
consumed in the reference draw order, so the event sets, the sorted annual maxima and the hit counts are bit
for bit the reference. Depths are the kernels' basin-average depths (the gather over each storm's
placements is bit-identical to the scalar kernel), the AEP grid is ``exp(log(min) + step i)`` with the
ends snapped, and the annualization goes through the Poisson-GPD mapping of
``stochastics.transposition.rate``. The per-storm levels interpolate in AS241 Z space (the
assembler), the AMS quantiles interpolate linearly in AS241 Z between adjacent sorted maxima.

The annualizing rate is ``lambda_basin = p * operative_rate``: the thinning probability ``p``
(``basin_hit_probability``, 1 for spatial catalogs) times the exposure aggregate ``sum(1 / Y_i)`` of
a record-count catalog or the declared rate of a calibrated or user-specified one. The analyzer runs
serially and keeps the ``max_degree_of_parallelism`` setting for the configuration round trip; it has no effect.
Where .NET's ``double.ExpM1`` and ``double.LogP1`` appear in the ceiling predictors they are the plain
``exp(x) - 1`` and ``log(1 + x)`` (the .NET implementations), reproduced as such.

Argument errors raise ``ValueError`` or ``TypeError`` and the ``InvalidOperationException`` is
``RuntimeError``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from stochastics._kernels import sampling as _compiled_sampling
from stochastics._dotnet.netmath import _net_max
from stochastics.catalog._messages import dotnet_fixed
from stochastics._dotnet import ARRIVAL_RATE_SOURCE_NAMES, DOTNET_NAN
from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.stratification import StormCatalogStratification
from stochastics.geometry.grid import Grid
from stochastics.geometry.mask import CellWeightMask
from stochastics.geometry.placements import ValidPlacementRegion, valid_placements
from stochastics.geometry.polygon import Polygon, Ring
from stochastics.geometry.rasterize import rasterize
from pynumerics.distributions import Poisson, standard_z
from pynumerics.multivariate import Multinomial
from stochastics._dotnet.netmath import _log
from stochastics.random import MersenneTwister, derive_seed
from stochastics.transposition.assembler import TotalProbabilityAssembler
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.rate import (
    ArrivalRateCalibration,
    ArrivalRateCalibrator,
    annual_aep_standard_error,
    max_estimable_annual_aep,
    per_storm_exceedance_probability,
)
from stochastics.transposition.selection import build_selection_table

__all__ = [
    "ARRIVAL_RATE_SOURCE_NAMES",
    "QUANTILE_CLAMPS",
    "CredibleRangeDiagnostics",
    "StormTranspositionAnalyzer",
    "StormTranspositionAnalyzerResult",
    "SweepCache",
    "aep_min_from_count",
    "aep_min_point",
    "beta_ceiling_mean",
    "beta_ceiling_median",
    "beta_ceiling_quantile",
    "calibrate_arrival_rate",
    "compute_diagnostics",
    "create_analyzer",
    "diagnostics_to_dict",
    "expected_linearized_aep_min",
    "expected_survival_at_max_given_count",
    "expected_survival_at_max_poisson",
    "exposure_window_return_period_cap",
    "improvement_exceedance_fractions",
    "measure_flat_tail_onset",
    "predicted_improvement_aep",
    "result_to_dict",
    "return_period_cap",
    "run_analyzer",
    "weighted_return_period_cap",
]

QUANTILE_CLAMPS: tuple[str, ...] = ("interior", "below_support", "above_support")
"""The AMS clamp flags; a token's index is the ``QuantileClamp`` value (0 interior, 1 below, 2 above)."""


_DOUBLE_EPSILON = 5e-324
_OPEN_UPPER_BOUND = float(np.nextafter(1.0, 0.0))
"""``Math.BitDecrement(1.0)``: the largest per-storm exceedance the assembler's open interval admits."""


def _read_only(array: np.ndarray) -> np.ndarray:
    """Return an array with its write flag cleared."""
    array.flags.writeable = False
    return array


def _float_array(values: object, name: str) -> np.ndarray:
    """Return a read-only one-dimensional float64 copy of ``values``."""
    array = np.array(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {array.shape}.")
    return _read_only(array)


def _int_array(values: object, name: str) -> np.ndarray:
    """Return a read-only one-dimensional int32 copy of ``values``."""
    array = np.array(values, dtype=np.int32)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {array.shape}.")
    return _read_only(array)


# --------------------------------------------------------------------------------------------
# Ceiling predictors (``CeilingPredictors``)
# --------------------------------------------------------------------------------------------

def _validate_rate(rate: float, name: str = "rate") -> float:
    """Return a positive finite rate, or raise naming the argument."""
    value = float(rate)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name}: The rate must be a positive finite value.")
    return value


def _validate_hit_probability(basin_hit_probability: float) -> float:
    """Return a hit probability in (0, 1], or raise."""
    value = float(basin_hit_probability)
    if not math.isfinite(value) or value <= 0.0 or value > 1.0:
        raise ValueError("basin_hit_probability: The basin hit probability must lie in (0, 1].")
    return value


def _validate_years(years: float, name: str) -> float:
    """Return a positive finite year length, or raise naming the argument."""
    value = float(years)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name}: The year length must be a positive finite value.")
    return value


def _validate_count(storm_count: int) -> int:
    """Return a storm count of at least 1, or raise."""
    value = int(storm_count)
    if value < 1:
        raise ValueError("storm_count: The storm count must be at least 1.")
    return value


def aep_min_point(basin_hit_probability: float, record_years: float) -> float:
    """Return the distribution-free pointwise floor ``p_hit / Y`` (``CeilingPredictors.AepMinPoint``).

    Parameters
    ----------
    basin_hit_probability : float
        The basin-to-domain ratio ``p_hit`` in (0, 1].
    record_years : float
        The catalog record length ``Y`` in years.

    Returns
    -------
    float
        The predicted minimum estimable annual exceedance probability.

    Raises
    ------
    ValueError
        If ``p_hit`` lies outside (0, 1] or the record years are not positive finite.

    Examples
    --------
    >>> aep_min_point(0.1, 40.0)
    0.0025
    """
    p = _validate_hit_probability(basin_hit_probability)
    years = _validate_years(record_years, "record_years")
    return p / years


def aep_min_from_count(arrival_rate: float, basin_hit_probability: float, storm_count: int) -> float:
    """Return the count-based floor ``lambda p_hit / (n + 1)`` (``CeilingPredictors.AepMinFromCount``).

    Parameters
    ----------
    arrival_rate : float
        The domain arrival rate λ in storms per year.
    basin_hit_probability : float
        The basin-to-domain ratio ``p_hit`` in (0, 1].
    storm_count : int
        The catalog storm count ``n`` (at least 1).

    Returns
    -------
    float
        The predicted minimum estimable annual exceedance probability.

    Raises
    ------
    ValueError
        If the rate is not positive finite, ``p_hit`` lies outside (0, 1], or the count is below 1.
    """
    rate = _validate_rate(arrival_rate)
    p = _validate_hit_probability(basin_hit_probability)
    n = _validate_count(storm_count)
    return rate * p / (n + 1.0)


def expected_survival_at_max_given_count(storm_count: int) -> float:
    """Return the exact conditional mean ``E[S(D_max) | n] = 1 / (n + 1)``, the Beta(1, n) mean.

    Parameters
    ----------
    storm_count : int
        The catalog storm count ``n`` (at least 1).

    Returns
    -------
    float
        The expected parent survival at the catalog maximum.

    Raises
    ------
    ValueError
        If the count is below 1.
    """
    n = _validate_count(storm_count)
    return 1.0 / (n + 1.0)


def expected_survival_at_max_poisson(expected_storm_count: float) -> float:
    """Return the exact Poisson-marginalized mean ``E[S(D_max)] = (1 - exp(-m)) / m``.

    Parameters
    ----------
    expected_storm_count : float
        The expected catalog storm count ``m = lambda Y`` (positive finite).

    Returns
    -------
    float
        The expected parent survival at the catalog maximum (empty catalogs contribute 1).

    Raises
    ------
    ValueError
        If ``m`` is not a positive finite value.
    """
    m = float(expected_storm_count)
    if not math.isfinite(m) or m <= 0.0:
        raise ValueError("expected_storm_count: The expected storm count must be a positive finite value.")
    return -(math.exp(-m) - 1.0) / m


def expected_linearized_aep_min(arrival_rate: float, basin_hit_probability: float, record_years: float) -> float:
    """Return the exact mean of the linearized ceiling ``(p_hit / Y) (1 - exp(-lambda Y))``.

    Parameters
    ----------
    arrival_rate : float
        The domain arrival rate λ in storms per year.
    basin_hit_probability : float
        The basin-to-domain ratio ``p_hit`` in (0, 1].
    record_years : float
        The catalog record length ``Y`` in years.

    Returns
    -------
    float
        The exact expected linearized minimum AEP.

    Raises
    ------
    ValueError
        If the rate is not positive finite, ``p_hit`` lies outside (0, 1], or the record years are not positive finite.
    """
    rate = _validate_rate(arrival_rate)
    return aep_min_point(basin_hit_probability, record_years) * -(math.exp(-rate * float(record_years)) - 1.0)


def beta_ceiling_mean(basin_rate: float, storm_count: int) -> float:
    """Return the exact mean of the Beta(1, n) ceiling law, ``lambda_basin / (n + 1)``.

    Parameters
    ----------
    basin_rate : float
        The annualizing rate ``lambda_basin`` in events per year.
    storm_count : int
        The catalog storm count ``n`` (at least 1).

    Returns
    -------
    float
        The mean linearized minimum AEP.

    Raises
    ------
    ValueError
        If the rate is not positive finite or the count is below 1.
    """
    rate = _validate_rate(basin_rate)
    n = _validate_count(storm_count)
    return rate / (n + 1.0)


def beta_ceiling_median(basin_rate: float, storm_count: int) -> float:
    """Return the exact median of the Beta(1, n) ceiling law, ``lambda_basin (1 - 2^(-1/n))``.

    Parameters
    ----------
    basin_rate : float
        The annualizing rate ``lambda_basin`` in events per year.
    storm_count : int
        The catalog storm count ``n`` (at least 1).

    Returns
    -------
    float
        The median linearized minimum AEP.

    Raises
    ------
    ValueError
        If the rate is not positive finite or the count is below 1.
    """
    return beta_ceiling_quantile(basin_rate, storm_count, 0.5)


def beta_ceiling_quantile(basin_rate: float, storm_count: int, probability: float) -> float:
    """Return the exact q-quantile of the Beta(1, n) ceiling law, ``lambda_basin (1 - (1 - q)^(1/n))``.

    Evaluated as ``lambda * -(exp(log(1 - q) / n) - 1)``, the .NET ``ExpM1`` and ``LogP1`` forms.

    Parameters
    ----------
    basin_rate : float
        The annualizing rate ``lambda_basin`` in events per year.
    storm_count : int
        The catalog storm count ``n`` (at least 1).
    probability : float
        The non-exceedance probability ``q`` in [0, 1].

    Returns
    -------
    float
        The q-quantile of the linearized minimum AEP.

    Raises
    ------
    ValueError
        If the rate is not positive finite, the count is below 1, or ``q`` lies outside [0, 1].
    """
    rate = _validate_rate(basin_rate)
    n = _validate_count(storm_count)
    q = float(probability)
    if not math.isfinite(q) or q < 0.0 or q > 1.0:
        raise ValueError("probability: The probability must lie in [0, 1].")
    return rate * -(math.exp(_log(-q + 1.0) / n) - 1.0)


def return_period_cap(annual_exceedance_probability: float) -> float:
    """Return the return-period cap ``1 / AEP`` of a ceiling probability.

    Parameters
    ----------
    annual_exceedance_probability : float
        The ceiling annual exceedance probability (positive finite).

    Returns
    -------
    float
        The return-period ceiling in years.

    Raises
    ------
    ValueError
        If the probability is not a positive finite value.
    """
    aep = float(annual_exceedance_probability)
    if not math.isfinite(aep) or aep <= 0.0:
        raise ValueError("annual_exceedance_probability: The ceiling probability must be a positive finite value.")
    return 1.0 / aep


def weighted_return_period_cap(arrival_rate: float, basin_hit_probability: float, exposure_sum: float,
                               max_storm_exposure_rate: float) -> float:
    """Return the exposure-weighted cap ``(1 / (lambda p_hit)) (sum(a) / a_max)``.

    Parameters
    ----------
    arrival_rate : float
        The catalog arrival rate λ in storms per year.
    basin_hit_probability : float
        The basin-to-domain ratio ``p_hit`` in (0, 1].
    exposure_sum : float
        The exposure-rate aggregate ``sum(1 / Y_i)`` in storms per year.
    max_storm_exposure_rate : float
        The exposure rate ``1 / Y`` of the catalog's maximum-depth storm.

    Returns
    -------
    float
        The weighted return-period ceiling in years.

    Raises
    ------
    ValueError
        If an argument is not a positive finite value or ``p_hit`` lies outside (0, 1].
    """
    rate = _validate_rate(arrival_rate)
    p = _validate_hit_probability(basin_hit_probability)
    total = float(exposure_sum)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("exposure_sum: The exposure sum must be a positive finite value.")
    a_max = float(max_storm_exposure_rate)
    if not math.isfinite(a_max) or a_max <= 0.0:
        raise ValueError("max_storm_exposure_rate: The maximum storm's exposure rate must be a positive finite value.")
    return total / (rate * p * a_max)


def exposure_window_return_period_cap(max_storm_exposure_years: float, basin_hit_probability: float) -> float:
    """Return the exposure-window cap ``Y_max / p_hit``.

    Parameters
    ----------
    max_storm_exposure_years : float
        The exposure window of the catalog's maximum-depth storm, in years.
    basin_hit_probability : float
        The basin-to-domain ratio ``p_hit`` in (0, 1].

    Returns
    -------
    float
        The exposure-window return-period ceiling in years.

    Raises
    ------
    ValueError
        If the window is not positive finite or ``p_hit`` lies outside (0, 1].
    """
    years = _validate_years(max_storm_exposure_years, "max_storm_exposure_years")
    p = _validate_hit_probability(basin_hit_probability)
    return years / p


# --------------------------------------------------------------------------------------------
# The improvement predictor
# --------------------------------------------------------------------------------------------

def predicted_improvement_aep(arrival_rate: float, exceedance_probabilities: Sequence[float],
                              storm_weights: Sequence[float] | None = None) -> float:
    """Return the predicted annual probability that SST improves on a basin-average record.

    Each synthetic event redraws a catalog storm ``j`` with probability ``q_j`` and places it afresh; with
    ``zeta_j`` the probability that a fresh placement of storm ``j`` gives a basin-average depth above the
    threshold (the observed record maximum, for the improvement question), the events exceeding the
    threshold arrive as a thinned Poisson process of rate ``lambda sum(q_j zeta_j)``, so

    ``AEP = 1 - exp(-lambda sum(q_j zeta_j))``,

    evaluated with ``expm1`` so a small product keeps its precision. With uniform selection
    (``q_j = 1 / n``, the default) this is ``1 - exp(-(lambda / n) sum(zeta_j))``.

    Parameters
    ----------
    arrival_rate : float
        The rate ``lambda`` of the events the fractions condition on, in events per year: the domain
        rate when each ``zeta_j`` counts placements that miss the basin (the analyzer's composed
        placement sets do), the operative catalog rate ``sum(1 / Y_i)`` of a record-count catalog.
    exceedance_probabilities : array_like
        The per-storm exceedance fractions ``zeta_j`` in [0, 1], one per catalog storm
        (``improvement_exceedance_fractions`` computes them exactly by enumeration).
    storm_weights : array_like, optional
        Non-negative selection weights parallel to the fractions, normalized here to ``q_j``; uniform
        when omitted. Pass the exposure rates ``1 / Y_j`` (times any selection weights) to match the
        analyzer's exposure-weighted storm draws.

    Returns
    -------
    float
        The predicted annual exceedance probability of the threshold, in [0, 1).

    Raises
    ------
    TypeError
        If ``exceedance_probabilities`` is None.
    ValueError
        If the rate is not positive finite, the fractions are not a nonempty one-dimensional array in
        [0, 1], or the weights are not finite, non-negative, parallel to the fractions and of positive sum.

    See Also
    --------
    improvement_exceedance_fractions : The exact per-storm fractions over composed placement sets.

    Notes
    -----
    The predictor is exact for the Poisson synthetic-year read given exact fractions; it describes the
    same event as the annual-maximum read, a synthetic annual maximum above the threshold. It does not
    involve the arrival process's dispersion, so under a non-Poisson arrival model it is the Poisson
    approximation.

    Examples
    --------
    >>> round(predicted_improvement_aep(10.0, [0.0, 0.2, 0.4]), 12)
    0.864664716763
    """
    rate = _validate_rate(arrival_rate, "arrival_rate")
    if exceedance_probabilities is None:
        raise TypeError("exceedance_probabilities must not be None.")
    zeta = np.asarray(exceedance_probabilities, dtype=np.float64)
    if zeta.ndim != 1 or zeta.size == 0:
        raise ValueError("exceedance_probabilities: The exceedance probabilities must be a nonempty "
                         f"one-dimensional array; got shape {zeta.shape}.")
    if not bool(np.all((zeta >= 0.0) & (zeta <= 1.0))):
        raise ValueError("exceedance_probabilities: Every exceedance probability must lie in [0, 1].")
    if storm_weights is None:
        mean = float(zeta.mean())
    else:
        weights = np.asarray(storm_weights, dtype=np.float64)
        if weights.shape != zeta.shape:
            raise ValueError(f"storm_weights: The weights must be parallel to the exceedance probabilities; got "
                             f"shape {weights.shape} for {zeta.shape}.")
        if not bool(np.all(np.isfinite(weights) & (weights >= 0.0))):
            raise ValueError("storm_weights: Every weight must be a finite non-negative value.")
        total = float(weights.sum())
        if total <= 0.0:
            raise ValueError("storm_weights: The weights must have a positive sum.")
        mean = float(np.dot(weights, zeta)) / total
    return float(-np.expm1(-rate * mean))


def improvement_exceedance_fractions(kernels: ResponseKernels, threshold: float,
                                     multiplier: float = 1.0) -> np.ndarray:
    """Return each storm's exact fraction of valid placements whose basin-average depth exceeds a threshold.

    ``zeta_j = |{v in V_j : D_j(v) > z}| / |V_j|``, enumerated over the composed placement set ``V_j``
    through ``ResponseKernels.enumerate_basin_average_depths``: the probability that a uniform fresh
    placement of storm ``j``, the analyzer's placement law, exceeds ``z`` strictly. These are the
    fractions ``predicted_improvement_aep`` takes; with ``z`` the observed basin-average record maximum
    they predict the probability of improving on the record.

    Parameters
    ----------
    kernels : stochastics.transposition.kernels.ResponseKernels
        Prepared response kernels over the catalog, watershed and placement region.
    threshold : float
        The basin-average depth threshold ``z``, in the catalog depth unit (in [US] or mm [SI]).
    multiplier : float, default 1.0
        The positive intensity multiplier applied to every placement.

    Returns
    -------
    numpy.ndarray
        The float64 fractions in [0, 1], one per catalog storm in catalog order.

    Raises
    ------
    TypeError
        If ``kernels`` is None or not a ``ResponseKernels``.
    RuntimeError
        If the kernels are not prepared.
    ValueError
        If the threshold is NaN, the multiplier is not positive finite, or a storm admits no valid placement.

    See Also
    --------
    predicted_improvement_aep : The annual improvement probability from these fractions.
    """
    if kernels is None:
        raise TypeError("kernels must not be None.")
    if not isinstance(kernels, ResponseKernels):
        raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
    if not kernels.is_prepared:
        raise RuntimeError("Call prepare() before evaluating improvement fractions.")
    level = float(threshold)
    if math.isnan(level):
        raise ValueError("threshold: The threshold must not be NaN.")
    factor = float(multiplier)
    if not math.isfinite(factor) or factor <= 0.0:
        raise ValueError("multiplier: The multiplier must be a positive finite value.")
    if kernels.storms_without_placements:
        raise ValueError(f"kernels: Storms {list(kernels.storms_without_placements)[:5]} admit no valid placement.")
    count = len(kernels.catalog.storms)
    fractions = np.empty(count, dtype=np.float64)
    for j in range(count):
        depths = kernels.enumerate_basin_average_depths(j, factor)
        fractions[j] = np.count_nonzero(depths > level) / depths.size
    return fractions


# --------------------------------------------------------------------------------------------
# The flat-tail onset, the result records
# --------------------------------------------------------------------------------------------

def measure_flat_tail_onset(aep_grid: Sequence[float], depths: Sequence[float], tolerance: float) -> float:
    """Measure the flat-tail onset of an assembled curve (``MeasureFlatTailOnset``).

    The largest annual AEP such that every deeper local slope, in standard-normal score by
    log-depth space, stays below the tolerance; the scan runs from the deep end of the grid.

    Parameters
    ----------
    aep_grid : array_like
        The annual AEP grid, ascending.
    depths : array_like
        The curve depths at the grid nodes.
    tolerance : float
        The flat-tail slope tolerance.

    Returns
    -------
    float
        The onset AEP, or NaN when the deepest slope already exceeds the tolerance or a
        non-positive depth ends the scan before any flat segment.

    Examples
    --------
    >>> measure_flat_tail_onset([1e-4, 1e-3, 1e-2, 1e-1], [10.0, 10.0, 10.0, 1.0], 0.01)
    0.01
    """
    grid = np.asarray(aep_grid, dtype=np.float64)
    values = np.asarray(depths, dtype=np.float64)
    if grid.ndim != 1 or values.shape != grid.shape:
        raise ValueError("aep_grid and depths must be one-dimensional arrays of the same length.")
    limit = float(tolerance)
    onset = math.nan
    for i in range(grid.size - 1):
        deep = float(values[i])
        shallow = float(values[i + 1])
        if deep <= 0.0 or shallow <= 0.0:
            break
        z_deep = float(standard_z(1.0 - float(grid[i])))
        z_shallow = float(standard_z(1.0 - float(grid[i + 1])))
        slope = (math.log(deep) - math.log(shallow)) / (z_deep - z_shallow)
        if slope >= limit:
            break
        onset = float(grid[i + 1])
    return onset


@dataclass(frozen=True, eq=False)
class SweepCache:
    """The cached brute-force sweep products behind the diagnostics table (the ``SweepCache``).

    Parameters
    ----------
    alpha_level_count : int
        The number of ``alpha(z)`` levels the sweep was built with.
    c_geom : float
        The empirical geometry ceiling ``C_geom``.
    c_geom_storm_index : int
        The storm attaining ``C_geom`` (-1 when no storm has a placement).
    c_geom_placement_index : int
        The placement attaining ``C_geom`` (-1 when none).
    best_depths : numpy.ndarray
        The per-storm best-placement depths (NaN for a storm without placements).
    best_placements : numpy.ndarray
        The per-storm best placements (-1 without placements).
    valid_placement_counts : numpy.ndarray
        The per-storm composed valid-placement counts.
    point_depth_max : float
        The catalog point-depth maximum ``D_max``.
    point_depth_max_storm_index : int
        The storm attaining the point-depth maximum.
    alpha_levels : numpy.ndarray
        The ``alpha(z)`` levels, ascending.
    alpha_values : numpy.ndarray
        The ``alpha(z)`` estimates (NaN where no storm qualifies).
    alpha_qualifying_counts : numpy.ndarray
        The per-level qualifying storm counts.
    """

    alpha_level_count: int
    c_geom: float
    c_geom_storm_index: int
    c_geom_placement_index: int
    best_depths: np.ndarray
    best_placements: np.ndarray
    valid_placement_counts: np.ndarray
    point_depth_max: float
    point_depth_max_storm_index: int
    alpha_levels: np.ndarray
    alpha_values: np.ndarray
    alpha_qualifying_counts: np.ndarray

    def __post_init__(self) -> None:
        """Freeze the arrays as read-only typed copies."""
        object.__setattr__(self, "best_depths", _float_array(self.best_depths, "best_depths"))
        object.__setattr__(self, "best_placements", _int_array(self.best_placements, "best_placements"))
        object.__setattr__(self, "valid_placement_counts",
                           _int_array(self.valid_placement_counts, "valid_placement_counts"))
        object.__setattr__(self, "alpha_levels", _float_array(self.alpha_levels, "alpha_levels"))
        object.__setattr__(self, "alpha_values", _float_array(self.alpha_values, "alpha_values"))
        object.__setattr__(self, "alpha_qualifying_counts",
                           _int_array(self.alpha_qualifying_counts, "alpha_qualifying_counts"))
        storms = self.best_depths.size
        if (self.best_placements.size != storms or self.valid_placement_counts.size != storms
                or self.alpha_levels.size != self.alpha_level_count or self.alpha_values.size != self.alpha_level_count
                or self.alpha_qualifying_counts.size != self.alpha_level_count):
            raise ValueError("The sweep arrays must be sized by the storm count and the alpha level count.")


@dataclass(frozen=True, eq=False)
class CredibleRangeDiagnostics:
    """The credible-range diagnostics table of a bound catalog and geometry (``CredibleRangeDiagnostics``).

    An immutable snapshot produced by ``StormTranspositionAnalyzer.compute_diagnostics`` (geometry only:
    ``flat_tail_onset_aep`` is NaN) or attached to every ``StormTranspositionAnalyzerResult`` (the onset
    measured on the synthetic-year read). ``to_dict`` gives the dictionary form
    ``diagnostics_to_dict`` publishes.

    Parameters
    ----------
    basin_area : float
        The rasterized watershed area ``A_B`` in squared grid units.
    domain_area : float
        The rasterized transposition-domain area ``A_D``.
    basin_hit_probability_geometric : float
        The geometric hit probability ``A_B / A_D``.
    record_years : float
        The catalog record length ``Y`` in years.
    storm_count : int
        The catalog storm count ``n``.
    arrival_rate : float
        The catalog arrival rate λ in storms per year.
    arrival_rate_source : str
        The rate's provenance as the reference member name (``"RecordCount"``, ``"Calibrated"``, ``"UserSpecified"``).
    exposure_sum : float
        The exposure-rate aggregate ``sum(1 / Y_i)``.
    rate_coherence_delta : float
        The rate-coherence diagnostic ``|lambda - sum(a)| / lambda``.
    basin_rate : float
        The annualizing basin rate ``lambda_basin = p * lambda``.
    max_storm_exposure_years : float
        The exposure window of the catalog-maximum storm (by source basin-average depth), in years.
    aep_min_point : float
        The distribution-free pointwise floor ``p_hit / Y``.
    return_period_cap_point : float
        The naive point return-period cap ``Y / p_hit``.
    weighted_return_period_cap : float
        The exposure-weighted cap ``(1 / (lambda p_hit)) (sum(a) / a_max)``; on a selection-weighted
        catalog ``sum(a s) / (lambda p_hit a_max s_max) = 1 / (lambda p_hit q_max)``, the mean
        recurrence of a draw of the maximum storm.
    exposure_window_return_period_cap : float
        The exposure-window cap ``Y_max / p_hit``; ``Y_max / (s_max p_hit)`` on a selection-weighted
        catalog (it equals the weighted cap only where ``lambda = sum(a s)``).
    weighted_floor_aep : float
        The exposure-weighted AEP floor ``lambda p_hit a_max / sum(a)``; ``lambda p_hit q_max`` on a
        selection-weighted catalog.
    c_geom_empirical : float
        The empirical geometry-aware basin-average ceiling ``C_geom``.
    c_geom_storm_index : int
        The catalog index of the storm attaining ``C_geom``.
    c_geom_placement_index : int
        The placement index attaining ``C_geom``.
    per_storm_best_depths : numpy.ndarray
        The per-storm best-placement basin-average depths.
    per_storm_best_placements : numpy.ndarray
        The per-storm best placement indices.
    per_storm_valid_placement_counts : numpy.ndarray
        The per-storm composed valid-placement counts.
    point_depth_max : float
        The catalog point-depth maximum ``D_max``.
    point_depth_max_storm_index : int
        The catalog index of the storm attaining ``D_max``.
    alpha_levels : numpy.ndarray
        The ``alpha(z)`` evaluation levels, ascending.
    alpha_values : numpy.ndarray
        The empirical overlap-success estimates per level (NaN where no storm qualifies).
    alpha_qualifying_storm_counts : numpy.ndarray
        The number of qualifying storms behind each estimate.
    beta_ceiling_mean : float
        The exact Beta(1, n) ceiling-law mean ``lambda_basin / (n + 1)``. The four Beta fields are NaN
        on a selection-weighted catalog: the probability-integral-transform argument needs storms
        drawn iid from the sampled parent, and under ``q`` the ceiling is ``lambda r Beta(1, n)`` with a
        ratio ``r = E[s | tail] / E[s]`` the catalog cannot estimate.
    beta_ceiling_median : float
        The exact Beta(1, n) ceiling-law median.
    beta_ceiling_lower05 : float
        The exact Beta(1, n) ceiling-law 5 percent quantile.
    beta_ceiling_upper95 : float
        The exact Beta(1, n) ceiling-law 95 percent quantile.
    flat_tail_onset_aep : float
        The measured flat-tail onset (NaN geometry-only or when no flat tail is detected).
    flat_tail_slope_tolerance : float
        The slope tolerance the onset was measured with.
    content_fingerprint : str
        The bound catalog's content fingerprint.
    master_seed : int
        The master seed of the analyzer configuration.
    grid_crs_token : str
        The catalog grid's CRS token.
    grid_rows : int
        The catalog grid's row count.
    grid_columns : int
        The catalog grid's column count.
    arrival_family : str, default "poisson"
        The arrival model's family; the exact-form columns below are filled for a non-Poisson model only (NaN, and
        absent from ``to_dict``, under Poisson).
    aep_min_from_count_exact : float, default NaN
        The exact ceiling ``1 - G_basin(1 - 1/(n + 1))`` beside the linearized ``lambda p / (n + 1)``.
    beta_ceiling_mean_exact : float, default NaN
        The exact annual Beta(1, n) ceiling mean ``E_B[1 - G_basin(1 - B)]``.
    beta_ceiling_median_exact : float, default NaN
        The exact annual ceiling median ``1 - G_basin(1 - B_0.5)``.
    beta_ceiling_lower05_exact : float, default NaN
        The exact annual ceiling 5 percent quantile.
    beta_ceiling_upper95_exact : float, default NaN
        The exact annual ceiling 95 percent quantile.
    """

    basin_area: float
    domain_area: float
    basin_hit_probability_geometric: float
    record_years: float
    storm_count: int
    arrival_rate: float
    arrival_rate_source: str
    exposure_sum: float
    rate_coherence_delta: float
    basin_rate: float
    max_storm_exposure_years: float
    aep_min_point: float
    return_period_cap_point: float
    weighted_return_period_cap: float
    exposure_window_return_period_cap: float
    weighted_floor_aep: float
    c_geom_empirical: float
    c_geom_storm_index: int
    c_geom_placement_index: int
    per_storm_best_depths: np.ndarray
    per_storm_best_placements: np.ndarray
    per_storm_valid_placement_counts: np.ndarray
    point_depth_max: float
    point_depth_max_storm_index: int
    alpha_levels: np.ndarray
    alpha_values: np.ndarray
    alpha_qualifying_storm_counts: np.ndarray
    beta_ceiling_mean: float
    beta_ceiling_median: float
    beta_ceiling_lower05: float
    beta_ceiling_upper95: float
    flat_tail_onset_aep: float
    flat_tail_slope_tolerance: float
    content_fingerprint: str
    master_seed: int
    grid_crs_token: str
    grid_rows: int
    grid_columns: int
    arrival_family: str = "poisson"
    aep_min_from_count_exact: float = math.nan
    beta_ceiling_mean_exact: float = math.nan
    beta_ceiling_median_exact: float = math.nan
    beta_ceiling_lower05_exact: float = math.nan
    beta_ceiling_upper95_exact: float = math.nan

    def __post_init__(self) -> None:
        """Freeze the arrays as read-only typed copies."""
        object.__setattr__(self, "per_storm_best_depths", _float_array(self.per_storm_best_depths, "per_storm_best_depths"))
        object.__setattr__(self, "per_storm_best_placements",
                           _int_array(self.per_storm_best_placements, "per_storm_best_placements"))
        object.__setattr__(self, "per_storm_valid_placement_counts",
                           _int_array(self.per_storm_valid_placement_counts, "per_storm_valid_placement_counts"))
        object.__setattr__(self, "alpha_levels", _float_array(self.alpha_levels, "alpha_levels"))
        object.__setattr__(self, "alpha_values", _float_array(self.alpha_values, "alpha_values"))
        object.__setattr__(self, "alpha_qualifying_storm_counts",
                           _int_array(self.alpha_qualifying_storm_counts, "alpha_qualifying_storm_counts"))

    def to_dict(self) -> dict[str, Any]:
        """Return the diagnostics as the published dictionary (the keys of ``diagnostics_to_dict``).

        Returns
        -------
        dict
            Scalars as Python values and the arrays as independent NumPy copies (float64 and int32); the arrival
            family and the exact-form ceiling columns only under a non-Poisson arrival model.
        """
        if self.arrival_family != "poisson":
            return {**self._base_dict(), "arrival_family": self.arrival_family,
                    "aep_min_from_count_exact": float(self.aep_min_from_count_exact),
                    "beta_ceiling_mean_exact": float(self.beta_ceiling_mean_exact),
                    "beta_ceiling_median_exact": float(self.beta_ceiling_median_exact),
                    "beta_ceiling_lower05_exact": float(self.beta_ceiling_lower05_exact),
                    "beta_ceiling_upper95_exact": float(self.beta_ceiling_upper95_exact)}
        return self._base_dict()

    def _base_dict(self) -> dict[str, Any]:
        """Return the Poisson-era dictionary."""
        return {
            "basin_area": float(self.basin_area),
            "domain_area": float(self.domain_area),
            "p_hit_geometric": float(self.basin_hit_probability_geometric),
            "record_years": float(self.record_years),
            "storm_count": int(self.storm_count),
            "arrival_rate": float(self.arrival_rate),
            "arrival_rate_source": str(self.arrival_rate_source),
            "exposure_sum": float(self.exposure_sum),
            "rate_coherence_delta": float(self.rate_coherence_delta),
            "basin_rate": float(self.basin_rate),
            "max_storm_exposure_years": float(self.max_storm_exposure_years),
            "aep_min_point": float(self.aep_min_point),
            "t_cap_point": float(self.return_period_cap_point),
            "t_cap_weighted": float(self.weighted_return_period_cap),
            "t_cap_exposure_window": float(self.exposure_window_return_period_cap),
            "weighted_floor_aep": float(self.weighted_floor_aep),
            "c_geom": float(self.c_geom_empirical),
            "c_geom_storm": int(self.c_geom_storm_index),
            "c_geom_placement": int(self.c_geom_placement_index),
            "per_storm_best_depths": np.array(self.per_storm_best_depths),
            "per_storm_best_placements": np.array(self.per_storm_best_placements),
            "per_storm_valid_placement_counts": np.array(self.per_storm_valid_placement_counts),
            "point_depth_max": float(self.point_depth_max),
            "point_depth_max_storm": int(self.point_depth_max_storm_index),
            "alpha_levels": np.array(self.alpha_levels),
            "alpha_values": np.array(self.alpha_values),
            "alpha_qualifying_storm_counts": np.array(self.alpha_qualifying_storm_counts),
            "beta_ceiling_mean": float(self.beta_ceiling_mean),
            "beta_ceiling_median": float(self.beta_ceiling_median),
            "beta_ceiling_lower05": float(self.beta_ceiling_lower05),
            "beta_ceiling_upper95": float(self.beta_ceiling_upper95),
            "flat_tail_onset_aep": float(self.flat_tail_onset_aep),
            "flat_tail_slope_tolerance": float(self.flat_tail_slope_tolerance),
            "content_fingerprint": str(self.content_fingerprint),
            "master_seed": int(self.master_seed),
            "grid_crs_token": str(self.grid_crs_token),
            "grid_rows": int(self.grid_rows),
            "grid_columns": int(self.grid_columns),
        }


@dataclass(frozen=True, eq=False)
class StormTranspositionAnalyzerResult:
    """One depth-frequency run of the analyzer (``StormTranspositionAnalyzerResult``).

    Both frequency reads on the annual AEP grid (the per-storm weighted read with its delta-method
    standard errors and the synthetic-year AMS read with its clamp flags), the AMS record, the
    per-stratum weight diagnostics, the credible-range diagnostics table and the run's provenance.
    ``to_dict`` gives the dictionary form ``result_to_dict`` publishes.

    Parameters
    ----------
    annual_aep_grid : numpy.ndarray
        The annual AEP grid, ascending (log-spaced from the minimum to the maximum annual AEP).
    per_storm_depths : numpy.ndarray
        The per-storm read's depth at each grid node (NaN where no level is interpolable).
    per_storm_annual_aep_standard_errors : numpy.ndarray
        The delta-method standard error of the annualized AEP at each node (NaN with the depth).
    ams_depths : numpy.ndarray
        The synthetic-year read's depth at each node.
    ams_clamp_flags : numpy.ndarray
        The clamp flag of each AMS read (int32: 0 interior, 1 below support, 2 above support).
    sorted_annual_maxima : numpy.ndarray
        The synthetic annual maxima sorted ascending (zero-hit years are exact zeros).
    max_annual_maximum : float
        The largest synthetic annual maximum.
    zero_hit_year_count : int
        The number of synthetic years with no basin hit.
    synthetic_years : int
        The number of synthetic years simulated.
    basin_rate : float
        The annualizing basin rate the run used.
    max_estimable_annual_aep : float
        The maximum estimable annual AEP ``1 - exp(-lambda_basin)`` of the per-storm read.
    events_per_stratum : numpy.ndarray
        The number of per-storm-read events per stratum (int32).
    stratum_masses : numpy.ndarray
        The nominal stratum masses.
    stratum_raw_weight_means : numpy.ndarray
        The per-stratum mean raw weight (exactly 1 under the uniform proposal).
    stratum_effective_sample_sizes : numpy.ndarray
        The per-stratum effective sample sizes ``(sum w)^2 / sum w^2``.
    stratum_max_weight_shares : numpy.ndarray
        The per-stratum maximum single-event weight share.
    run_level_effective_sample_size : float
        The run-level effective sample size over every per-storm-read event.
    skipped_event_mass : float
        The mass routed through the non-exceeding channel by the minimum-basin-depth skip.
    diagnostics : CredibleRangeDiagnostics
        The diagnostics table, with the flat-tail onset measured on this run's AMS read.
    """

    annual_aep_grid: np.ndarray
    per_storm_depths: np.ndarray
    per_storm_annual_aep_standard_errors: np.ndarray
    ams_depths: np.ndarray
    ams_clamp_flags: np.ndarray
    sorted_annual_maxima: np.ndarray
    max_annual_maximum: float
    zero_hit_year_count: int
    synthetic_years: int
    basin_rate: float
    max_estimable_annual_aep: float
    events_per_stratum: np.ndarray
    stratum_masses: np.ndarray
    stratum_raw_weight_means: np.ndarray
    stratum_effective_sample_sizes: np.ndarray
    stratum_max_weight_shares: np.ndarray
    run_level_effective_sample_size: float
    skipped_event_mass: float
    diagnostics: CredibleRangeDiagnostics

    def __post_init__(self) -> None:
        """Freeze the arrays as read-only typed copies."""
        for name in ("annual_aep_grid", "per_storm_depths", "per_storm_annual_aep_standard_errors", "ams_depths",
                     "sorted_annual_maxima", "stratum_masses", "stratum_raw_weight_means",
                     "stratum_effective_sample_sizes", "stratum_max_weight_shares"):
            object.__setattr__(self, name, _float_array(getattr(self, name), name))
        for name in ("ams_clamp_flags", "events_per_stratum"):
            object.__setattr__(self, name, _int_array(getattr(self, name), name))
        if not isinstance(self.diagnostics, CredibleRangeDiagnostics):
            raise TypeError("diagnostics must be a CredibleRangeDiagnostics.")

    def to_dict(self) -> dict[str, Any]:
        """Return the result as the published dictionary (the keys of ``result_to_dict``).

        Returns
        -------
        dict
            Scalars as Python values, the arrays as independent NumPy copies, and the diagnostics
            under ``"diagnostics"`` as their dictionary.
        """
        return {
            "annual_aep_grid": np.array(self.annual_aep_grid),
            "per_storm_depths": np.array(self.per_storm_depths),
            "per_storm_annual_aep_se": np.array(self.per_storm_annual_aep_standard_errors),
            "ams_depths": np.array(self.ams_depths),
            "ams_clamp_flags": np.array(self.ams_clamp_flags),
            "sorted_annual_maxima": np.array(self.sorted_annual_maxima),
            "max_annual_maximum": float(self.max_annual_maximum),
            "zero_hit_year_count": int(self.zero_hit_year_count),
            "synthetic_years": int(self.synthetic_years),
            "basin_rate": float(self.basin_rate),
            "max_estimable_annual_aep": float(self.max_estimable_annual_aep),
            "events_per_stratum": np.array(self.events_per_stratum),
            "stratum_masses": np.array(self.stratum_masses),
            "stratum_raw_weight_means": np.array(self.stratum_raw_weight_means),
            "stratum_effective_sample_sizes": np.array(self.stratum_effective_sample_sizes),
            "stratum_max_weight_shares": np.array(self.stratum_max_weight_shares),
            "run_level_effective_sample_size": float(self.run_level_effective_sample_size),
            "skipped_event_mass": float(self.skipped_event_mass),
            "diagnostics": self.diagnostics.to_dict(),
        }


# --------------------------------------------------------------------------------------------
# The analyzer
# --------------------------------------------------------------------------------------------

def _grids_match(grid: Grid, expected: Grid) -> bool:
    """Return whether two grids are structurally identical (dimensions, origin, cell size, CRS token)."""
    return (grid.rows == expected.rows and grid.columns == expected.columns and grid.origin_x == expected.origin_x
            and grid.origin_y == expected.origin_y and grid.cell_width == expected.cell_width
            and grid.cell_height == expected.cell_height and grid.has_same_crs(expected))


def _polygon_to_dict(polygon: Polygon | None) -> list[dict[str, list[float]]] | None:
    """Return a polygon as a list of ``{"x": [...], "y": [...]}`` rings, or None."""
    if polygon is None:
        return None
    return [{"x": ring.x.tolist(), "y": ring.y.tolist()} for ring in polygon.rings]


def _polygon_from_dict(rings: object) -> Polygon | None:
    """Return a polygon from its ring list form, or None."""
    if rings is None:
        return None
    if not isinstance(rings, Sequence) or isinstance(rings, (str, bytes)):
        raise TypeError("A polygon must be a list of rings, each a mapping with 'x' and 'y' lists.")
    for index, ring in enumerate(rings):
        if not isinstance(ring, Mapping) or "x" not in ring or "y" not in ring:
            raise ValueError(f"polygon ring {index} must be a mapping with 'x' and 'y' lists.")
    return Polygon(Ring(ring["x"], ring["y"]) for ring in rings)


class _PlacementTable:
    """Every storm's composed placement set, concatenated for vectorized placement draws."""

    def __init__(self, kernels: ResponseKernels) -> None:
        # The kernels build the concatenated sets once per prepared binding for the enumeration
        # sweep; reading them here avoids rebuilding the same arrays on every analyzer read.
        placements, offsets = kernels._sweep_inputs()[:2]
        self.placements = placements
        self.offsets = offsets
        self.counts = np.diff(offsets)

    def sample(self, storms: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
        """Draw each event's placement as ``selection.sample_placement`` does, one uniform per event.

        The position is ``n - 1`` when ``u * n >= n - 1`` and ``int(u * n)`` otherwise, with ``n``
        the storm's placement count, element by element.
        """
        if storms.size == 0:
            return np.zeros(0, dtype=np.int64)
        n = self.counts[storms]
        if bool(np.any(n == 0)):
            raise ValueError("placements must not be empty.")
        if bool(np.any(np.isnan(uniforms))):
            raise ValueError("uniform must not be NaN.")
        scaled = uniforms * n
        position = np.where(scaled >= n - 1, n - 1, scaled.astype(np.int64))
        if bool(np.any(position < 0)):
            value = float(uniforms[int(np.flatnonzero(position < 0)[0])])
            raise ValueError(f"uniform maps outside the placement set; got {value!r}.")
        return self.placements[self.offsets[storms] + position]


def _evaluate_depths(kernels: ResponseKernels, storms: np.ndarray, placements: np.ndarray) -> np.ndarray:
    """Evaluate the basin-average depth of presampled (storm, placement) events into their slots.

    Events are grouped by storm and each group is evaluated at its own placements by the compiled
    gather (``ResponseKernels.basin_average_depths_at``), bit-identical to the scalar kernel; the
    slot addressing keeps the result independent of the grouping, as the reference slot writes keep
    it independent of the thread count.
    """
    depths = np.zeros(storms.size, dtype=np.float64)
    if storms.size == 0:
        return depths
    order = np.argsort(storms, kind="stable")
    sorted_storms = storms[order]
    boundaries = np.flatnonzero(np.diff(sorted_storms)) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [storms.size]])
    for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
        slots = order[start:end]
        depths[slots] = kernels.basin_average_depths_at(int(sorted_storms[start]), placements[slots])
    return depths


def _poisson_cdf_table(rate: float) -> np.ndarray:
    """Build the cumulative Poisson CDF table of a rate, monotone, extended until it reaches 1 (``BuildPoissonCdfTable``)."""
    poisson = Poisson(rate)
    capacity = int(math.ceil(rate + 40.0 * math.sqrt(rate) + 64.0))
    table: list[float] = []
    previous = 0.0
    for k in range(capacity):
        value = _net_max(float(poisson.cdf(float(k))), previous)
        table.append(value)
        previous = value
        if value >= 1.0:
            break
    if table[-1] < 1.0:
        table.append(1.0)
    return np.array(table, dtype=np.float64)


def _read_ams_quantiles(sorted_maxima: np.ndarray, aep_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Read the AMS quantiles at the grid: Weibull positions, linear in AS241 Z, with clamp flags (``ReadAmsQuantiles``)."""
    years = sorted_maxima.size
    denominator = years + 1.0
    lowest = 1.0 / denominator
    highest = years / denominator
    depths = np.zeros(aep_grid.size, dtype=np.float64)
    flags = np.zeros(aep_grid.size, dtype=np.int32)
    for i in range(aep_grid.size):
        anep = 1.0 - float(aep_grid[i])
        if anep <= lowest:
            depths[i] = sorted_maxima[0]
            flags[i] = 1
        elif anep >= highest:
            depths[i] = sorted_maxima[years - 1]
            flags[i] = 2
        else:
            r = min(max(int(math.floor(anep * denominator)), 1), years - 1)
            low_position = r / denominator
            high_position = (r + 1) / denominator
            z_low = float(standard_z(low_position))
            z_high = float(standard_z(high_position))
            z = float(standard_z(anep))
            fraction = (z - z_low) / (z_high - z_low)
            depths[i] = float(sorted_maxima[r - 1]) + (float(sorted_maxima[r]) - float(sorted_maxima[r - 1])) * fraction
            flags[i] = 0
    return depths, flags


class StormTranspositionAnalyzer:
    """The Layer 1 depth-frequency workbench of stochastic storm transposition (``StormTranspositionAnalyzer``).

    Bind a catalog (``bind_storm_catalog``) and the geometry (``bind_geometry`` with masks, or
    ``rasterize_and_bind_geometry`` from the configured polygons), then ``validate`` and ``run``, or
    ``compute_diagnostics`` for the geometry-only table. Bindings are shared read-only references carried
    by ``clone``; the configuration round-trips through ``to_dict`` and ``from_dict``.

    Parameters
    ----------
    strata_count : int, default 1
        The number of depth-rank strata K of the per-storm read (1 is plain SST).
    events_per_stratum : int, default 10000
        The per-storm-read event allocation per stratum.
    synthetic_years : int, default 10000
        The synthetic record length of the AMS read, in years.
    basin_hit_probability : float, default 1.0
        The top-hat thinning probability ``p`` of the annualizing rate; 1 is the spatial convention.
    min_annual_aep : float, default 1e-4
        The smallest annual AEP of the grid.
    max_annual_aep : float, default 0.5
        The largest annual AEP of the grid.
    aep_grid_nodes : int, default 200
        The number of nodes of the log-spaced annual AEP grid.
    alpha_level_count : int, default 25
        The number of ``alpha(z)`` levels of the diagnostics (linear from the median to the maximum point depth).
    minimum_basin_depth : float, default 0.0
        The frequent-event skip threshold of the per-storm read (0 disables it; the AMS read is never thinned).
    flat_tail_slope_tolerance : float, default 0.01
        The flat-tail slope tolerance in normal-score by log-depth space.
    prng_seed : int, default 12345
        The master seed every sampling stream descends from.
    max_degree_of_parallelism : int, default -1
        Kept for the configuration round trip; the analyzer runs serially and results never depend on it.
    expected_content_fingerprint : str, optional
        The catalog content fingerprint this configuration expects (None accepts any catalog).
    require_fingerprint_match : bool, default False
        True makes a fingerprint mismatch a binding error instead of a validation warning.
    watershed_polygon : stochastics.geometry.Polygon, optional
        The watershed polygon rasterized by ``rasterize_and_bind_geometry``.
    domain_polygon : stochastics.geometry.Polygon, optional
        The transposition-domain polygon rasterized by ``rasterize_and_bind_geometry``.

    Examples
    --------
    >>> from datetime import datetime
    >>> import numpy as np
    >>> from stochastics.catalog import make_catalog, make_grid, make_storm
    >>> from stochastics.geometry import CellWeightMask
    >>> grid = make_grid(0.0, 0.0, 1.0, 1.0, 1, 1, "TEST")
    >>> storms = [make_storm(np.full((1, 1, 1), depth, np.float32), 0, 0, 1.0, datetime(2000 + i, 1, 1), 0, 0, depth, 40.0)
    ...           for i, depth in enumerate([1.0, 2.0, 3.0, 4.0])]
    >>> catalog = make_catalog(grid, storms, 40.0, 72.0, 24.0, arrival_rate=2.0, arrival_rate_source="user_specified")
    >>> cell = CellWeightMask(grid, [0], [1.0], 1.0)
    >>> analyzer = StormTranspositionAnalyzer(events_per_stratum=200, synthetic_years=300, min_annual_aep=0.01)
    >>> analyzer.bind_storm_catalog(catalog)
    >>> analyzer.bind_geometry(cell, cell)
    >>> result = analyzer.run()
    >>> result.basin_rate, float(result.diagnostics.c_geom_empirical)
    (2.0, 4.0)
    """

    def __init__(self, *, strata_count: int = 1, events_per_stratum: int = 10000, synthetic_years: int = 10000,
                 basin_hit_probability: float = 1.0, min_annual_aep: float = 1e-4, max_annual_aep: float = 0.5,
                 aep_grid_nodes: int = 200, alpha_level_count: int = 25, minimum_basin_depth: float = 0.0,
                 flat_tail_slope_tolerance: float = 0.01, prng_seed: int = 12345,
                 max_degree_of_parallelism: int = -1, expected_content_fingerprint: str | None = None,
                 require_fingerprint_match: bool = False, watershed_polygon: Polygon | None = None,
                 domain_polygon: Polygon | None = None) -> None:
        self._strata_count = int(strata_count)
        self._events_per_stratum = int(events_per_stratum)
        self._synthetic_years = int(synthetic_years)
        self._basin_hit_probability = float(basin_hit_probability)
        self._min_annual_aep = float(min_annual_aep)
        self._max_annual_aep = float(max_annual_aep)
        self._aep_grid_nodes = int(aep_grid_nodes)
        self._alpha_level_count = int(alpha_level_count)
        self._minimum_basin_depth = float(minimum_basin_depth)
        self._flat_tail_slope_tolerance = float(flat_tail_slope_tolerance)
        self._prng_seed = int(prng_seed)
        self._max_degree_of_parallelism = int(max_degree_of_parallelism)
        self._expected_content_fingerprint = None if expected_content_fingerprint is None else str(expected_content_fingerprint)
        self._require_fingerprint_match = bool(require_fingerprint_match)
        self.watershed_polygon = watershed_polygon
        self.domain_polygon = domain_polygon
        self._catalog: StormCatalog | None = None
        self._watershed_mask: CellWeightMask | None = None
        self._domain_mask: CellWeightMask | None = None
        self._placement_region: ValidPlacementRegion | None = None
        self._kernels: ResponseKernels | None = None
        self._stratification: StormCatalogStratification | None = None
        self._sweep_cache: SweepCache | None = None
        self._restored_sweep = False
        self._arrival_model: Any = None

    # -- configuration ------------------------------------------------------------------------

    @property
    def arrival_model(self) -> Any:
        """The storm-arrival count model of the annual link and the AMS read (None: Poisson, bit for bit).

        Only the family and its count parameters are read: the mean is the resolved basin rate (``with_mean``). A
        water-year-coupled model classes each event by its basin-average depth here, so the analyzer's basin must be
        the model's reference scale; its class masses are re-read from the per-storm assembler.
        """
        return self._arrival_model

    @arrival_model.setter
    def arrival_model(self, value: Any) -> None:
        if value is not None and not hasattr(value, "annual_aep"):
            raise TypeError(f"arrival_model must be an arrival model or None; got {type(value).__name__}.")
        self._arrival_model = None if value is None or value.is_poisson else value

    @property
    def watershed_polygon(self) -> Polygon | None:
        """The optional watershed polygon (rasterized onto the catalog grid by ``rasterize_and_bind_geometry``)."""
        return self._watershed_polygon

    @watershed_polygon.setter
    def watershed_polygon(self, value: Polygon | None) -> None:
        if value is not None and not isinstance(value, Polygon):
            raise TypeError(f"watershed_polygon must be a Polygon or None; got {type(value).__name__}.")
        self._watershed_polygon = value

    @property
    def domain_polygon(self) -> Polygon | None:
        """The optional transposition-domain polygon."""
        return self._domain_polygon

    @domain_polygon.setter
    def domain_polygon(self, value: Polygon | None) -> None:
        if value is not None and not isinstance(value, Polygon):
            raise TypeError(f"domain_polygon must be a Polygon or None; got {type(value).__name__}.")
        self._domain_polygon = value

    @property
    def strata_count(self) -> int:
        """The number of depth-rank strata K (changing it discards the stratification)."""
        return self._strata_count

    @strata_count.setter
    def strata_count(self, value: int) -> None:
        count = int(value)
        if count != self._strata_count:
            self._strata_count = count
            self._stratification = None

    @property
    def events_per_stratum(self) -> int:
        """The per-storm-read event allocation per stratum."""
        return self._events_per_stratum

    @events_per_stratum.setter
    def events_per_stratum(self, value: int) -> None:
        self._events_per_stratum = int(value)

    @property
    def synthetic_years(self) -> int:
        """The synthetic record length of the AMS read, in years."""
        return self._synthetic_years

    @synthetic_years.setter
    def synthetic_years(self, value: int) -> None:
        self._synthetic_years = int(value)

    @property
    def basin_hit_probability(self) -> float:
        """The top-hat thinning probability ``p`` of the annualizing rate."""
        return self._basin_hit_probability

    @basin_hit_probability.setter
    def basin_hit_probability(self, value: float) -> None:
        self._basin_hit_probability = float(value)

    @property
    def min_annual_aep(self) -> float:
        """The smallest annual AEP of the grid."""
        return self._min_annual_aep

    @min_annual_aep.setter
    def min_annual_aep(self, value: float) -> None:
        self._min_annual_aep = float(value)

    @property
    def max_annual_aep(self) -> float:
        """The largest annual AEP of the grid."""
        return self._max_annual_aep

    @max_annual_aep.setter
    def max_annual_aep(self, value: float) -> None:
        self._max_annual_aep = float(value)

    @property
    def aep_grid_nodes(self) -> int:
        """The number of nodes of the log-spaced annual AEP grid."""
        return self._aep_grid_nodes

    @aep_grid_nodes.setter
    def aep_grid_nodes(self, value: int) -> None:
        self._aep_grid_nodes = int(value)

    @property
    def alpha_level_count(self) -> int:
        """The number of ``alpha(z)`` levels (changing it discards the sweep cache)."""
        return self._alpha_level_count

    @alpha_level_count.setter
    def alpha_level_count(self, value: int) -> None:
        count = int(value)
        if count != self._alpha_level_count:
            self._alpha_level_count = count
            self._sweep_cache = None

    @property
    def minimum_basin_depth(self) -> float:
        """The frequent-event skip threshold of the per-storm read (0 disables it)."""
        return self._minimum_basin_depth

    @minimum_basin_depth.setter
    def minimum_basin_depth(self, value: float) -> None:
        self._minimum_basin_depth = float(value)

    @property
    def flat_tail_slope_tolerance(self) -> float:
        """The flat-tail slope tolerance."""
        return self._flat_tail_slope_tolerance

    @flat_tail_slope_tolerance.setter
    def flat_tail_slope_tolerance(self, value: float) -> None:
        self._flat_tail_slope_tolerance = float(value)

    @property
    def prng_seed(self) -> int:
        """The master seed every sampling stream descends from."""
        return self._prng_seed

    @prng_seed.setter
    def prng_seed(self, value: int) -> None:
        self._prng_seed = int(value)

    @property
    def max_degree_of_parallelism(self) -> int:
        """The worker limit, kept for the configuration round trip (the analyzer runs serially)."""
        return self._max_degree_of_parallelism

    @max_degree_of_parallelism.setter
    def max_degree_of_parallelism(self, value: int) -> None:
        self._max_degree_of_parallelism = int(value)

    @property
    def expected_content_fingerprint(self) -> str | None:
        """The catalog content fingerprint this configuration expects, or None."""
        return self._expected_content_fingerprint

    @expected_content_fingerprint.setter
    def expected_content_fingerprint(self, value: str | None) -> None:
        self._expected_content_fingerprint = None if value is None else str(value)

    @property
    def require_fingerprint_match(self) -> bool:
        """Whether a fingerprint mismatch at bind is an error instead of a validation warning."""
        return self._require_fingerprint_match

    @require_fingerprint_match.setter
    def require_fingerprint_match(self, value: bool) -> None:
        self._require_fingerprint_match = bool(value)

    # -- bindings -----------------------------------------------------------------------------

    @property
    def catalog(self) -> StormCatalog | None:
        """The bound storm catalog, or None before binding."""
        return self._catalog

    @property
    def watershed_mask(self) -> CellWeightMask | None:
        """The bound watershed mask, or None before geometry binding."""
        return self._watershed_mask

    @property
    def domain_mask(self) -> CellWeightMask | None:
        """The bound transposition-domain mask, or None before geometry binding."""
        return self._domain_mask

    @property
    def placement_region(self) -> ValidPlacementRegion | None:
        """The bound geometric valid-placement region, or None before geometry binding."""
        return self._placement_region

    def _fingerprint_matches(self, catalog: StormCatalog) -> bool:
        """Return whether the catalog's fingerprint matches the expected one (case-insensitively)."""
        expected = self._expected_content_fingerprint
        return expected is None or expected.lower() == catalog.content_fingerprint.lower()

    def bind_storm_catalog(self, catalog: StormCatalog) -> None:
        """Bind the storm catalog (held by reference); geometry bound on a different grid is unbound.

        Parameters
        ----------
        catalog : stochastics.catalog.StormCatalog
            The catalog to bind.

        Raises
        ------
        TypeError
            If the catalog is not a ``StormCatalog``.
        RuntimeError
            If ``require_fingerprint_match`` is set and the catalog's fingerprint differs from the expected one.
        """
        if not isinstance(catalog, StormCatalog):
            raise TypeError("The catalog cannot be None." if catalog is None
                            else f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
        if self._require_fingerprint_match and not self._fingerprint_matches(catalog):
            raise RuntimeError(f"The catalog fingerprint {catalog.content_fingerprint} does not match the expected "
                               f"{self._expected_content_fingerprint} and RequireFingerprintMatch is set.")
        self._catalog = catalog
        self._stratification = None
        self._sweep_cache = None
        if self._watershed_mask is not None and not _grids_match(self._watershed_mask.grid, catalog.grid):
            self._watershed_mask = None
            self._domain_mask = None
            self._placement_region = None
        self._kernels = None

    def bind_geometry(self, watershed: CellWeightMask, domain: CellWeightMask,
                      placement_region: ValidPlacementRegion | None = None) -> None:
        """Bind the transposition geometry as prebuilt masks.

        Parameters
        ----------
        watershed : stochastics.geometry.CellWeightMask
            The watershed mask on the catalog grid (held by reference).
        domain : stochastics.geometry.CellWeightMask
            The transposition-domain mask on the catalog grid (the diagnostics' domain area).
        placement_region : stochastics.geometry.ValidPlacementRegion, optional
            The valid-placement region; None computes it from the two masks under the cover rule.

        Raises
        ------
        RuntimeError
            If no catalog is bound.
        TypeError
            If a mask is not a ``CellWeightMask``.
        ValueError
            If a mask or the region lives on a grid differing from the catalog grid.
        """
        if self._catalog is None:
            raise RuntimeError("Bind the storm catalog before the geometry.")
        if not isinstance(watershed, CellWeightMask):
            raise TypeError("The watershed mask cannot be None." if watershed is None
                            else f"watershed must be a CellWeightMask; got {type(watershed).__name__}.")
        if not isinstance(domain, CellWeightMask):
            raise TypeError("The domain mask cannot be None." if domain is None
                            else f"domain must be a CellWeightMask; got {type(domain).__name__}.")
        if not _grids_match(watershed.grid, self._catalog.grid):
            raise ValueError("watershed: The watershed mask grid must match the catalog grid.")
        if not _grids_match(domain.grid, self._catalog.grid):
            raise ValueError("domain: The domain mask grid must match the catalog grid.")
        if placement_region is not None:
            if not isinstance(placement_region, ValidPlacementRegion):
                raise TypeError(f"placement_region must be a ValidPlacementRegion; got {type(placement_region).__name__}.")
            if not _grids_match(placement_region.grid, self._catalog.grid):
                raise ValueError("placement_region: The placement region grid must match the catalog grid.")
        self._watershed_mask = watershed
        self._domain_mask = domain
        self._placement_region = placement_region if placement_region is not None else valid_placements(watershed, domain)
        self._kernels = None
        self._sweep_cache = None

    def rasterize_and_bind_geometry(self) -> None:
        """Rasterize the configured polygons onto the bound catalog's grid and bind the geometry.

        Raises
        ------
        RuntimeError
            If no catalog is bound or either polygon is unset.
        """
        if self._catalog is None:
            raise RuntimeError("Bind the storm catalog before the geometry.")
        if self._watershed_polygon is None or self._domain_polygon is None:
            raise RuntimeError("Set the watershed and domain polygons before rasterizing.")
        watershed = rasterize(self._watershed_polygon, self._catalog.grid)
        domain = rasterize(self._domain_polygon, self._catalog.grid)
        self.bind_geometry(watershed, domain)

    def bind_prepared_kernels(self, kernels: ResponseKernels, domain: CellWeightMask) -> None:
        """Bind prepared kernels (their catalog, watershed and region) with a domain mask, keeping the kernels.

        The seam of the prepared-kernels cache: the restored kernels are used as they are instead of
        being rebuilt from the bindings.

        Parameters
        ----------
        kernels : stochastics.transposition.ResponseKernels
            The prepared kernels.
        domain : stochastics.geometry.CellWeightMask
            The transposition-domain mask on the catalog grid.

        Raises
        ------
        TypeError
            If the kernels are not a ``ResponseKernels``.
        """
        if not isinstance(kernels, ResponseKernels):
            raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
        self._restored_sweep = False
        self.bind_storm_catalog(kernels.catalog)
        self.bind_geometry(kernels.watershed, domain, kernels.placement_region)
        self._kernels = kernels

    def bind_sweep(self, sweep: SweepCache) -> None:
        """Bind restored sweep products (the cache's diagnostic arrays) instead of sweeping the placements.

        Parameters
        ----------
        sweep : SweepCache
            The sweep products of the bound catalog and geometry at this analyzer's ``alpha_level_count``.
            A later ``bind_storm_catalog`` or ``bind_geometry`` discards them, after which ``prepare_sweep``
            and ``compute_diagnostics`` refuse until ``bind_prepared_kernels`` binds a current preparation
            (a cache is rebuilt explicitly, never replaced by a silent sweep).

        Raises
        ------
        TypeError
            If the sweep is not a ``SweepCache``.
        RuntimeError
            If no catalog and geometry are bound, the sweep's alpha level count differs from the
            analyzer's, or its arrays are not sized by the bound catalog.
        """
        if not isinstance(sweep, SweepCache):
            raise TypeError(f"sweep must be a SweepCache; got {type(sweep).__name__}.")
        if self._catalog is None or self._placement_region is None:
            raise RuntimeError("Bind the storm catalog and geometry before binding sweep products.")
        if sweep.alpha_level_count != self._alpha_level_count:
            raise RuntimeError("Analyzer alpha-level settings differ; explicitly rebuild the preparation bundle.")
        if sweep.best_depths.size != len(self._catalog.storms):
            raise RuntimeError("The sweep products are not sized by the bound catalog; rebuild the preparation.")
        self._sweep_cache = sweep
        self._restored_sweep = True

    # -- validation and runs ------------------------------------------------------------------

    def resolve_basin_rate(self, catalog: StormCatalog | None = None) -> float:
        """Return the annualizing basin rate ``p * operative_rate`` of a catalog (the bound one by default).

        Parameters
        ----------
        catalog : stochastics.catalog.StormCatalog, optional
            The catalog; None takes the bound catalog.

        Returns
        -------
        float
            ``lambda_basin`` in events per year.

        Raises
        ------
        RuntimeError
            If no catalog is given and none is bound.
        """
        if catalog is None:
            catalog = self._catalog
        if catalog is None:
            raise RuntimeError("Bind the storm catalog before resolving the basin rate.")
        return self._basin_hit_probability * catalog.operative_arrival_rate

    def _get_or_create_kernels(self) -> ResponseKernels:
        """Return the response kernels for the current bindings, creating them when needed."""
        if self._kernels is None:
            assert self._catalog is not None and self._watershed_mask is not None and self._placement_region is not None
            self._kernels = ResponseKernels(self._catalog, self._watershed_mask, self._placement_region)
        return self._kernels

    def prepare_kernels(self) -> ResponseKernels:
        """Return the prepared response kernels of the current bindings (the calibrator's reuse seam).

        Returns
        -------
        stochastics.transposition.ResponseKernels
            The prepared kernels.

        Raises
        ------
        RuntimeError
            If the catalog or geometry is unbound.
        """
        if self._catalog is None or self._watershed_mask is None or self._placement_region is None:
            raise RuntimeError("Bind the storm catalog and geometry before preparing kernels.")
        kernels = self._get_or_create_kernels()
        kernels.prepare()
        return kernels

    def _get_or_create_stratification(self) -> StormCatalogStratification:
        """Return the stratification of the bound catalog, creating it when needed."""
        if self._stratification is None:
            assert self._catalog is not None
            self._stratification = StormCatalogStratification(self._catalog, self._strata_count)
        return self._stratification

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the settings, the bindings, the fingerprint expectation, the catalog and the kernel composition.

        Returns
        -------
        tuple
            ``(is_valid, messages)``; errors start with ``"Error: "`` and warnings with ``"Warning: "``.
            Validation prepares the kernels (a bind-time cost).
        """
        messages: list[str] = []
        is_valid = True
        if self._strata_count < 1:
            is_valid = False
            messages.append("Error: The strata count must be at least 1.")
        if self._events_per_stratum < 1:
            is_valid = False
            messages.append("Error: The events per stratum must be at least 1.")
        if self._synthetic_years < 1:
            is_valid = False
            messages.append("Error: The synthetic years must be at least 1.")
        p = self._basin_hit_probability
        if not math.isfinite(p) or p <= 0.0 or p > 1.0:
            is_valid = False
            messages.append("Error: The basin hit probability must lie in (0, 1].")
        low, high = self._min_annual_aep, self._max_annual_aep
        if not math.isfinite(low) or not math.isfinite(high) or low <= 0.0 or high >= 1.0 or low >= high:
            is_valid = False
            messages.append("Error: The annual AEP grid range must satisfy 0 < MinAnnualAep < MaxAnnualAep < 1.")
        if self._aep_grid_nodes < 2:
            is_valid = False
            messages.append("Error: The AEP grid must have at least 2 nodes.")
        if self._alpha_level_count < 1:
            is_valid = False
            messages.append("Error: The alpha level count must be at least 1.")
        if not math.isfinite(self._minimum_basin_depth) or self._minimum_basin_depth < 0.0:
            is_valid = False
            messages.append("Error: The minimum basin depth must be a non-negative finite value.")
        if not math.isfinite(self._flat_tail_slope_tolerance) or self._flat_tail_slope_tolerance <= 0.0:
            is_valid = False
            messages.append("Error: The flat-tail slope tolerance must be a positive finite value.")

        catalog = self._catalog
        if catalog is None:
            is_valid = False
            messages.append("Error: No storm catalog is bound; call BindStormCatalog before running.")
        else:
            if not self._fingerprint_matches(catalog):
                if self._require_fingerprint_match:
                    is_valid = False
                    messages.append(f"Error: The bound catalog fingerprint {catalog.content_fingerprint} does not "
                                    f"match the expected {self._expected_content_fingerprint}.")
                else:
                    messages.append(f"Warning: The bound catalog fingerprint {catalog.content_fingerprint} does not "
                                    f"match the expected {self._expected_content_fingerprint}.")
            catalog_valid, catalog_messages = catalog.validate()
            if not catalog_valid:
                is_valid = False
            messages.extend(catalog_messages)
            if self._strata_count >= 1 and self._strata_count > len(catalog.storms):
                is_valid = False
                messages.append(f"Error: The strata count ({self._strata_count}) cannot exceed the catalog storm "
                                f"count ({len(catalog.storms)}).")
            max_estimable = max_estimable_annual_aep(_net_max(self.resolve_basin_rate(catalog), _DOUBLE_EPSILON))
            if self._max_annual_aep > max_estimable:
                messages.append(f"Warning: MaxAnnualAep ({dotnet_fixed(self._max_annual_aep, 3)}) exceeds the maximum "
                                f"estimable annual AEP 1 − e^(−λ_basin) = {dotnet_fixed(max_estimable, 3)}; "
                                "per-storm-read nodes above it hold the curve bottom.")

        if self._watershed_mask is None or self._domain_mask is None or self._placement_region is None:
            is_valid = False
            messages.append("Error: No transposition geometry is bound; call BindGeometry or RasterizeAndBindGeometry "
                            "before running.")
        elif catalog is not None:
            kernels = self._get_or_create_kernels()
            kernels_valid, kernel_messages = kernels.validate()
            if not kernels_valid:
                is_valid = False
            messages.extend(kernel_messages)
        return (is_valid, messages)

    def _create_aep_grid(self) -> np.ndarray:
        """Create the log-spaced annual AEP grid, ascending, with exact ends (``CreateAepGrid``)."""
        nodes = self._aep_grid_nodes
        grid = np.zeros(nodes, dtype=np.float64)
        log_min = math.log(self._min_annual_aep)
        step = (math.log(self._max_annual_aep) - log_min) / (nodes - 1)
        for i in range(nodes):
            grid[i] = math.exp(log_min + step * i)
        grid[0] = self._min_annual_aep
        grid[nodes - 1] = self._max_annual_aep
        return grid

    def run(self) -> StormTranspositionAnalyzerResult:
        """Run both frequency reads and assemble the result.

        Returns
        -------
        StormTranspositionAnalyzerResult
            Both reads on the annual AEP grid, the AMS record, the per-stratum weight diagnostics and the
            credible-range diagnostics table.

        Raises
        ------
        RuntimeError
            If ``validate`` reports errors.
        """
        is_valid, messages = self.validate()
        if not is_valid:
            raise RuntimeError("The analyzer configuration is invalid: "
                               + " ".join(m for m in messages if m.startswith("Error")))
        catalog = self._catalog
        assert catalog is not None
        kernels = self._get_or_create_kernels()
        kernels.prepare()
        stratification = self._get_or_create_stratification()
        basin_rate = self.resolve_basin_rate(catalog)
        aep_grid = self._create_aep_grid()

        # --- the per-storm weighted read ---
        strata = stratification.strata_count
        events = self._events_per_stratum
        total_events = strata * events
        event_storms = np.zeros(total_events, dtype=np.int64)
        event_placements = np.zeros(total_events, dtype=np.int64)
        # The two streams are separate generators, so drawing each stream's uniforms as one block
        # consumes exactly the values the per-event loop drew, in the same order.
        storm_uniforms = MersenneTwister(derive_seed(self._prng_seed, "Storms")).next_doubles(total_events)
        placement_uniforms = MersenneTwister(derive_seed(self._prng_seed, "Placements")).next_doubles(total_events)
        placement_table = _PlacementTable(kernels)
        for s in range(strata):
            members = np.asarray(stratification.storms_in_stratum(s), dtype=np.int64)
            cumulative = np.asarray(build_selection_table(catalog, members), dtype=np.float64)
            total = float(cumulative[-1])
            block = slice(s * events, (s + 1) * events)
            event_storms[block] = members[Multinomial.categorical_indices(cumulative, storm_uniforms[block] * total)]
        event_placements = placement_table.sample(event_storms, placement_uniforms)
        event_depths = _evaluate_depths(kernels, event_storms, event_placements)

        assembler = TotalProbabilityAssembler()
        skipped_mass = 0.0
        weight_sums = [0.0] * strata
        weight_square_sums = [0.0] * strata
        max_weights = [0.0] * strata
        masses = stratification.stratum_masses
        threshold = self._minimum_basin_depth
        for s in range(strata):
            weight = float(masses[s]) / events
            depths = event_depths[s * events:(s + 1) * events]
            skipped = (depths < threshold) if threshold > 0.0 else np.zeros(depths.size, dtype=bool)
            skipped_count = int(np.count_nonzero(skipped))
            # The kept events enter in event order and the skipped draws only accumulate per-bin
            # masses, so adding each group in bulk leaves the assembler as the per-event calls did;
            # every running sum below repeats its one addition per event, in order.
            if skipped_count:
                assembler.add_non_exceeding_events(weight, s, skipped_count)
                skipped_mass = float(_compiled_sampling.repeated_sum(skipped_mass, weight, skipped_count))
            assembler.add_events(depths[~skipped], weight, s)
            weight_sums[s] = float(_compiled_sampling.repeated_sum(weight_sums[s], weight, events))
            weight_square_sums[s] = float(_compiled_sampling.repeated_sum(weight_square_sums[s], weight * weight,
                                                                          events))
            if events:
                max_weights[s] = _net_max(max_weights[s], weight)

        model = self._basin_arrivals(basin_rate, assembler)
        per_storm_exceedance = np.zeros(aep_grid.size, dtype=np.float64)
        for i in range(aep_grid.size):
            inverse = (per_storm_exceedance_probability(basin_rate, float(aep_grid[i])) if model is None
                       else float(model.per_event_exceedance(float(aep_grid[i]))))
            per_storm_exceedance[i] = min(inverse, _OPEN_UPPER_BOUND)
        per_storm_depths = assembler.compute_levels(per_storm_exceedance)
        annual_se = np.zeros(aep_grid.size, dtype=np.float64)
        finite = [i for i in range(aep_grid.size) if math.isfinite(float(per_storm_depths[i]))]
        for i in range(aep_grid.size):
            if not math.isfinite(float(per_storm_depths[i])):
                annual_se[i] = math.nan
        if finite:
            per_storm_se = assembler.compute_standard_errors([float(per_storm_depths[i]) for i in finite])
            for k, i in enumerate(finite):
                annual_se[i] = (annual_aep_standard_error(basin_rate, float(per_storm_exceedance[i]),
                                                          float(per_storm_se[k])) if model is None
                                else float(model.aep_standard_error(float(per_storm_exceedance[i]),
                                                                    float(per_storm_se[k]))))

        raw_weight_means = np.ones(strata, dtype=np.float64)
        ess = np.zeros(strata, dtype=np.float64)
        max_shares = np.zeros(strata, dtype=np.float64)
        run_weight_sum = 0.0
        run_weight_square_sum = 0.0
        for s in range(strata):
            ess[s] = weight_sums[s] * weight_sums[s] / weight_square_sums[s]
            max_shares[s] = max_weights[s] / weight_sums[s]
            run_weight_sum += weight_sums[s]
            run_weight_square_sum += weight_square_sums[s]
        run_ess = run_weight_sum * run_weight_sum / run_weight_square_sum

        # --- the synthetic-year AMS read ---
        if model is None:
            sorted_maxima, zero_hit_years = self._simulate_annual_maxima(catalog, kernels, basin_rate)
        else:
            sorted_maxima, zero_hit_years = self._simulate_model_maxima(catalog, kernels, model)
        ams_depths, ams_flags = _read_ams_quantiles(sorted_maxima, aep_grid)
        flat_tail_onset = measure_flat_tail_onset(aep_grid, ams_depths, self._flat_tail_slope_tolerance)
        diagnostics = self._build_diagnostics(basin_rate, flat_tail_onset, model)

        return StormTranspositionAnalyzerResult(
            annual_aep_grid=aep_grid,
            per_storm_depths=per_storm_depths,
            per_storm_annual_aep_standard_errors=annual_se,
            ams_depths=ams_depths,
            ams_clamp_flags=ams_flags,
            sorted_annual_maxima=sorted_maxima,
            max_annual_maximum=float(sorted_maxima[-1]) if sorted_maxima.size > 0 else math.nan,
            zero_hit_year_count=zero_hit_years,
            synthetic_years=self._synthetic_years,
            basin_rate=basin_rate,
            max_estimable_annual_aep=max_estimable_annual_aep(basin_rate) if model is None else model.max_annual_aep,
            events_per_stratum=np.full(strata, events, dtype=np.int32),
            stratum_masses=masses,
            stratum_raw_weight_means=raw_weight_means,
            stratum_effective_sample_sizes=ess,
            stratum_max_weight_shares=max_shares,
            run_level_effective_sample_size=run_ess,
            skipped_event_mass=skipped_mass,
            diagnostics=diagnostics,
        )

    def _basin_arrivals(self, basin_rate: float, assembler: TotalProbabilityAssembler | None) -> Any:
        """Return the arrival model at the basin rate (None for Poisson), the coupled class masses re-read."""
        model = self._arrival_model
        if model is None:
            return None
        model = model.with_mean(basin_rate)
        if model.family == "water-year-coupled" and assembler is not None:
            # A run re-reads the class masses from the per-storm read; the geometry-only table keeps the model's own.
            tail = np.asarray(assembler.compute_exceedance_probabilities(list(model.boundaries.tolist())),
                              dtype=np.float64)
            tail = np.minimum.accumulate(np.minimum(tail, 1.0))
            model = model.with_class_masses(tail - np.append(tail[1:], 0.0))
        return model

    def _sample_hits(self, catalog: StormCatalog, kernels: ResponseKernels, hit_count: int) -> np.ndarray:
        """Draw ``hit_count`` AMS hits on the ``AnnualStorms`` and ``AnnualPlacements`` streams, return their depths."""
        members = np.arange(len(catalog.storms), dtype=np.int64)
        cumulative = np.asarray(build_selection_table(catalog, members), dtype=np.float64)
        total = float(cumulative[-1])
        storm_uniforms = MersenneTwister(derive_seed(self._prng_seed, "AnnualStorms")).next_doubles(hit_count)
        placement_uniforms = MersenneTwister(derive_seed(self._prng_seed, "AnnualPlacements")).next_doubles(hit_count)
        storms = np.asarray(Multinomial.categorical_indices(cumulative, storm_uniforms * total), dtype=np.int64)
        placements = _PlacementTable(kernels).sample(storms, placement_uniforms)
        return _evaluate_depths(kernels, storms, placements)

    def _simulate_model_maxima(self, catalog: StormCatalog, kernels: ResponseKernels,
                               model: Any) -> tuple[np.ndarray, int]:
        """Simulate the AMS under a non-Poisson arrival model on the AMS streams (sorted maxima, zero-hit years)."""
        from stochastics.transposition.arrivals import coupled_year_maxima

        years = self._synthetic_years
        if model.family == "water-year-coupled":
            maxima, zero_hit_years = coupled_year_maxima(
                model, years, lambda name: derive_seed(self._prng_seed, "Annual" + name),
                lambda count: self._sample_hits(catalog, kernels, count))
            return np.sort(maxima, kind="stable"), zero_hit_years
        hit_uniforms = MersenneTwister(derive_seed(self._prng_seed, "AnnualHitCounts")).next_doubles(years)
        counts = np.asarray(model.count_ppf(hit_uniforms), dtype=np.int64)
        depths = self._sample_hits(catalog, kernels, int(counts.sum()))
        maxima = np.zeros(years, dtype=np.float64)
        _compiled_sampling.year_maxima(counts, depths, maxima)
        return np.sort(maxima, kind="stable"), int(np.count_nonzero(counts == 0))

    def _simulate_annual_maxima(self, catalog: StormCatalog, kernels: ResponseKernels,
                                basin_rate: float) -> tuple[np.ndarray, int]:
        """Simulate the synthetic-year AMS record (``SimulateAnnualMaxima``): sorted maxima and the zero-hit count."""
        # Each stream is its own generator: its uniforms are drawn as one block in the order the
        # per-year loop drew them (every count first, then a storm and a placement per hit).
        years = self._synthetic_years
        table = _poisson_cdf_table(basin_rate)
        hit_uniforms = MersenneTwister(derive_seed(self._prng_seed, "AnnualHitCounts")).next_doubles(years)
        counts = np.asarray(Multinomial.categorical_indices(table, hit_uniforms, inclusive=True), dtype=np.int64)
        zero_hit_years = int(np.count_nonzero(counts == 0))
        members = np.arange(len(catalog.storms), dtype=np.int64)
        cumulative = np.asarray(build_selection_table(catalog, members), dtype=np.float64)
        total = float(cumulative[-1])
        hit_count = int(counts.sum())
        storm_uniforms = MersenneTwister(derive_seed(self._prng_seed, "AnnualStorms")).next_doubles(hit_count)
        placement_uniforms = MersenneTwister(derive_seed(self._prng_seed, "AnnualPlacements")).next_doubles(hit_count)
        storms = np.asarray(Multinomial.categorical_indices(cumulative, storm_uniforms * total), dtype=np.int64)
        placements = _PlacementTable(kernels).sample(storms, placement_uniforms)
        depths = _evaluate_depths(kernels, storms, placements)
        maxima = np.zeros(years, dtype=np.float64)
        _compiled_sampling.year_maxima(counts, depths, maxima)
        return np.sort(maxima, kind="stable"), zero_hit_years

    def compute_diagnostics(self) -> CredibleRangeDiagnostics:
        """Compute the credible-range diagnostics from the bound catalog and geometry alone (the onset is NaN).

        Returns
        -------
        CredibleRangeDiagnostics
            The diagnostics table.

        Raises
        ------
        RuntimeError
            If the catalog or geometry is unbound, or a restored sweep was discarded by a configuration change.
        """
        if self._catalog is None:
            raise RuntimeError("Bind the storm catalog before computing diagnostics.")
        if self._watershed_mask is None or self._domain_mask is None or self._placement_region is None:
            raise RuntimeError("Bind the transposition geometry before computing diagnostics.")
        model = self._basin_arrivals(self.resolve_basin_rate(self._catalog), None)
        return self._build_diagnostics(self.resolve_basin_rate(self._catalog), math.nan, model)

    def _build_diagnostics(self, basin_rate: float, flat_tail_onset: float,
                           model: Any = None) -> CredibleRangeDiagnostics:
        """Build the diagnostics table from the bindings and the cached sweep products (``BuildDiagnostics``)."""
        catalog = self._catalog
        assert catalog is not None and self._watershed_mask is not None and self._domain_mask is not None
        cache = self.prepare_sweep()
        basin_area = self._watershed_mask.total_area
        domain_area = self._domain_mask.total_area
        p_hit = basin_area / domain_area
        storms = catalog.storms
        max_storm = 0
        for j in range(1, len(storms)):
            if storms[j].source_basin_average_depth > storms[max_storm].source_basin_average_depth:
                max_storm = j
        max_storm_exposure_years = storms[max_storm].exposure_years
        # The selection rate a_max s_max and the selection sum: the unweighted exposure terms bit for bit when s = 1.
        max_storm_weight = catalog.selection_weight(max_storm)
        max_storm_exposure_rate = 1.0 / max_storm_exposure_years * max_storm_weight
        selection_sum = catalog.selection_sum
        storm_count = len(storms)
        weighted = catalog.has_selection_weights
        return CredibleRangeDiagnostics(
            basin_area=basin_area,
            domain_area=domain_area,
            basin_hit_probability_geometric=p_hit,
            record_years=catalog.record_years,
            storm_count=storm_count,
            arrival_rate=catalog.arrival_rate,
            arrival_rate_source=ARRIVAL_RATE_SOURCE_NAMES[catalog.arrival_rate_source],
            exposure_sum=catalog.exposure_sum,
            rate_coherence_delta=catalog.rate_coherence_delta,
            basin_rate=basin_rate,
            max_storm_exposure_years=max_storm_exposure_years,
            aep_min_point=aep_min_point(p_hit, catalog.record_years),
            return_period_cap_point=catalog.record_years / p_hit,
            weighted_return_period_cap=weighted_return_period_cap(catalog.arrival_rate, p_hit, selection_sum,
                                                                  max_storm_exposure_rate),
            exposure_window_return_period_cap=exposure_window_return_period_cap(
                max_storm_exposure_years / max_storm_weight, p_hit),
            weighted_floor_aep=catalog.arrival_rate * p_hit * max_storm_exposure_rate / selection_sum,
            c_geom_empirical=cache.c_geom,
            c_geom_storm_index=cache.c_geom_storm_index,
            c_geom_placement_index=cache.c_geom_placement_index,
            per_storm_best_depths=cache.best_depths,
            per_storm_best_placements=cache.best_placements,
            per_storm_valid_placement_counts=cache.valid_placement_counts,
            point_depth_max=cache.point_depth_max,
            point_depth_max_storm_index=cache.point_depth_max_storm_index,
            alpha_levels=cache.alpha_levels,
            alpha_values=cache.alpha_values,
            alpha_qualifying_storm_counts=cache.alpha_qualifying_counts,
            beta_ceiling_mean=DOTNET_NAN if weighted else beta_ceiling_mean(basin_rate, storm_count),
            beta_ceiling_median=DOTNET_NAN if weighted else beta_ceiling_median(basin_rate, storm_count),
            beta_ceiling_lower05=DOTNET_NAN if weighted else beta_ceiling_quantile(basin_rate, storm_count, 0.05),
            beta_ceiling_upper95=DOTNET_NAN if weighted else beta_ceiling_quantile(basin_rate, storm_count, 0.95),
            flat_tail_onset_aep=flat_tail_onset,
            flat_tail_slope_tolerance=self._flat_tail_slope_tolerance,
            content_fingerprint=catalog.content_fingerprint,
            master_seed=self._prng_seed,
            grid_crs_token=catalog.grid.crs,
            grid_rows=catalog.grid.rows,
            grid_columns=catalog.grid.columns,
            **({} if model is None else {
                "arrival_family": model.family,
                "aep_min_from_count_exact": float(model.annual_aep(1.0 / (storm_count + 1.0))),
                "beta_ceiling_mean_exact": DOTNET_NAN if weighted else model.beta_ceiling_mean(storm_count),
                "beta_ceiling_median_exact": DOTNET_NAN if weighted else model.beta_ceiling_quantile(storm_count, 0.5),
                "beta_ceiling_lower05_exact": (DOTNET_NAN if weighted
                                               else model.beta_ceiling_quantile(storm_count, 0.05)),
                "beta_ceiling_upper95_exact": (DOTNET_NAN if weighted
                                               else model.beta_ceiling_quantile(storm_count, 0.95))}),
        )

    def prepare_sweep(self) -> SweepCache:
        """Return the brute-force sweep products of the bindings, computing and caching them when needed.

        The sweep enumerates every composed valid placement of every storm exactly: the per-storm best
        placements and depths (the empirical ``C_geom`` arm), the per-storm point depths, and the
        ``alpha(z)`` grid over the favorable placements (those putting the storm's peak cell inside the
        watershed). The cache is invalidated by re-binding and by an ``alpha_level_count`` change.

        Returns
        -------
        SweepCache
            The sweep products.

        Raises
        ------
        RuntimeError
            If the catalog or geometry is unbound, or a restored sweep was discarded by a configuration change.
        """
        if self._sweep_cache is not None:
            return self._sweep_cache
        if self._restored_sweep:
            raise RuntimeError("Analyzer preparation settings changed; explicitly rebuild the preparation bundle.")
        if self._catalog is None or self._watershed_mask is None or self._placement_region is None:
            raise RuntimeError("Bind the storm catalog and geometry before preparing the sweep.")
        catalog = self._catalog
        kernels = self._get_or_create_kernels()
        kernels.prepare()
        grid = catalog.grid
        storm_count = len(catalog.storms)
        watershed_cells = np.zeros(grid.cell_count, dtype=bool)
        watershed_cells[self._watershed_mask.cell_indices] = True
        anchor_row = self._placement_region.anchor_row
        anchor_column = self._placement_region.anchor_column
        columns = grid.columns
        rows = grid.rows

        best_depths = np.zeros(storm_count, dtype=np.float64)
        best_placements = np.zeros(storm_count, dtype=np.int32)
        valid_counts = np.zeros(storm_count, dtype=np.int32)
        point_depths = np.zeros(storm_count, dtype=np.float64)
        favorable_depths: list[np.ndarray] = []
        favorable_missing: list[int] = []
        for j in range(storm_count):
            storm = catalog.storms[j]
            placements = kernels.valid_placements(j)
            valid_counts[j] = placements.size
            collapsed = kernels.collapsed_field(j)[:storm.footprint_rows * storm.footprint_columns]
            # The storm's point depth: the first cell attaining the largest total (the strictly greater scan from
            # 0, which a NaN cell never passes).
            peak_cell = 0
            point_max = 0.0
            if collapsed.size:
                cells = np.where(np.isnan(collapsed), -math.inf, collapsed)
                candidate = int(np.argmax(cells))
                if cells[candidate] > 0.0:
                    peak_cell = candidate
                    point_max = float(cells[candidate])
            point_depths[j] = point_max
            peak_row = peak_cell // storm.footprint_columns + storm.footprint_row
            peak_column = peak_cell % storm.footprint_columns + storm.footprint_column
            depths = kernels.enumerate_basin_average_depths(j)
            best = -math.inf
            best_placement = -1
            if depths.size:
                finite = ~np.isnan(depths)
                if bool(finite.any()):
                    candidates = np.where(finite, depths, -math.inf)
                    index = int(np.argmax(candidates))
                    if candidates[index] > -math.inf:
                        best = float(candidates[index])
                        best_placement = int(placements[index])
            row_offsets = placements // columns - anchor_row
            column_offsets = placements % columns - anchor_column
            reader_rows = peak_row - row_offsets
            reader_columns = peak_column - column_offsets
            inside = (reader_rows >= 0) & (reader_rows < rows) & (reader_columns >= 0) & (reader_columns < columns)
            favorable = np.zeros(placements.size, dtype=bool)
            if bool(inside.any()):
                favorable[inside] = watershed_cells[reader_rows[inside] * columns + reader_columns[inside]]
            best_depths[j] = best if placements.size > 0 else math.nan
            best_placements[j] = best_placement
            chosen = depths[favorable]
            missing = np.isnan(chosen)
            # Array.Sort orders NaN first; LowerBound then steps past them, so they count only in the denominator.
            favorable_depths.append(np.concatenate([chosen[missing], np.sort(chosen[~missing], kind="stable")]))
            favorable_missing.append(int(missing.sum()))

        c_geom = -math.inf
        c_geom_storm = -1
        point_depth_max = -math.inf
        point_depth_max_storm = -1
        for j in range(storm_count):
            if best_depths[j] > c_geom:
                c_geom = float(best_depths[j])
                c_geom_storm = j
            if point_depths[j] > point_depth_max:
                point_depth_max = float(point_depths[j])
                point_depth_max_storm = j

        sorted_point_depths = np.sort(point_depths, kind="stable")
        z_start = float(sorted_point_depths[(storm_count - 1) // 2])
        z_end = point_depth_max
        count = self._alpha_level_count
        levels = np.zeros(count, dtype=np.float64)
        alphas = np.zeros(count, dtype=np.float64)
        qualifying = np.zeros(count, dtype=np.int32)
        for k in range(count):
            z = z_end if count == 1 else z_start + (z_end - z_start) * k / (count - 1.0)
            levels[k] = z
            total = 0.0
            qualified = 0
            for j in range(storm_count):
                sorted_favorable = favorable_depths[j]
                if point_depths[j] <= z or sorted_favorable.size == 0:
                    continue
                leading = favorable_missing[j]
                first_at_or_above = leading + int(np.searchsorted(sorted_favorable[leading:], z, side="left"))
                total += (sorted_favorable.size - first_at_or_above) / float(sorted_favorable.size)
                qualified += 1
            alphas[k] = total / qualified if qualified > 0 else math.nan
            qualifying[k] = qualified

        self._sweep_cache = SweepCache(
            alpha_level_count=count,
            c_geom=c_geom,
            c_geom_storm_index=c_geom_storm,
            c_geom_placement_index=int(best_placements[c_geom_storm]) if c_geom_storm >= 0 else -1,
            best_depths=best_depths,
            best_placements=best_placements,
            valid_placement_counts=valid_counts,
            point_depth_max=point_depth_max,
            point_depth_max_storm_index=point_depth_max_storm,
            alpha_levels=levels,
            alpha_values=alphas,
            alpha_qualifying_counts=qualifying,
        )
        return self._sweep_cache

    # -- copies and configuration records -----------------------------------------------------

    def clone(self) -> StormTranspositionAnalyzer:
        """Return a copy: the configuration copied, the bindings and prepared state shared by reference.

        Returns
        -------
        StormTranspositionAnalyzer
            The copy.
        """
        clone = StormTranspositionAnalyzer(
            strata_count=self._strata_count, events_per_stratum=self._events_per_stratum,
            synthetic_years=self._synthetic_years, basin_hit_probability=self._basin_hit_probability,
            min_annual_aep=self._min_annual_aep, max_annual_aep=self._max_annual_aep,
            aep_grid_nodes=self._aep_grid_nodes, alpha_level_count=self._alpha_level_count,
            minimum_basin_depth=self._minimum_basin_depth, flat_tail_slope_tolerance=self._flat_tail_slope_tolerance,
            prng_seed=self._prng_seed, max_degree_of_parallelism=self._max_degree_of_parallelism,
            expected_content_fingerprint=self._expected_content_fingerprint,
            require_fingerprint_match=self._require_fingerprint_match,
            watershed_polygon=self._watershed_polygon, domain_polygon=self._domain_polygon)
        clone._catalog = self._catalog
        clone._watershed_mask = self._watershed_mask
        clone._domain_mask = self._domain_mask
        clone._placement_region = self._placement_region
        clone._kernels = self._kernels
        clone._stratification = self._stratification
        clone._sweep_cache = self._sweep_cache
        clone._restored_sweep = self._restored_sweep
        clone._arrival_model = self._arrival_model
        return clone

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration (never the bindings) as a plain dictionary.

        Returns
        -------
        dict
            The settings keyed by their names, ``"type"`` ``"StormTranspositionAnalyzer"``, and the
            polygons as ring lists (``{"x": [...], "y": [...]}``) or None. A non-Poisson ``arrival_model`` adds
            the key ``"arrival_model"``: its ``provenance()`` record, its ``mean`` and, for the empirical and
            water-year-coupled families, the ``record_counts`` (and ``water_years``) its hashes name, so
            ``from_dict`` rebuilds the same law; a Poisson analyzer writes no such key (its dictionary is unchanged).
        """
        settings = {
            "type": "StormTranspositionAnalyzer",
            "strata_count": self._strata_count,
            "events_per_stratum": self._events_per_stratum,
            "synthetic_years": self._synthetic_years,
            "basin_hit_probability": self._basin_hit_probability,
            "min_annual_aep": self._min_annual_aep,
            "max_annual_aep": self._max_annual_aep,
            "aep_grid_nodes": self._aep_grid_nodes,
            "alpha_level_count": self._alpha_level_count,
            "minimum_basin_depth": self._minimum_basin_depth,
            "flat_tail_slope_tolerance": self._flat_tail_slope_tolerance,
            "prng_seed": self._prng_seed,
            "max_degree_of_parallelism": self._max_degree_of_parallelism,
            "expected_content_fingerprint": self._expected_content_fingerprint,
            "require_fingerprint_match": self._require_fingerprint_match,
            "watershed_polygon": _polygon_to_dict(self._watershed_polygon),
            "domain_polygon": _polygon_to_dict(self._domain_polygon),
        }
        model = self._arrival_model
        if model is not None:
            record: dict[str, Any] = {"provenance": model.provenance(), "mean": float(model.mean)}
            if getattr(model, "record_counts", None) is not None:
                record["record_counts"] = np.asarray(model.record_counts, dtype=np.int64).tolist()
            if getattr(model, "water_years", None) is not None:
                record["water_years"] = np.asarray(model.water_years, dtype=np.int64).tolist()
            settings["arrival_model"] = record
        return settings

    @classmethod
    def from_dict(cls, element: Mapping[str, Any]) -> StormTranspositionAnalyzer:
        """Create an analyzer from its configuration dictionary (missing keys take the defaults).

        Parameters
        ----------
        element : mapping
            A dictionary as ``to_dict`` writes it.

        Returns
        -------
        StormTranspositionAnalyzer
            The configured, unbound analyzer.

        Raises
        ------
        TypeError
            If the element is not a mapping.
        ValueError
            If its ``"type"`` names another class, or an ``"arrival_model"`` record names an unknown family or data
            that do not match its hashes.
        """
        if not isinstance(element, Mapping):
            raise TypeError("The element cannot be None." if element is None
                            else f"element must be a mapping; got {type(element).__name__}.")
        kind = element.get("type", "StormTranspositionAnalyzer")
        if kind != "StormTranspositionAnalyzer":
            raise ValueError(f"element describes a {kind!r}, not a StormTranspositionAnalyzer.")
        defaults = cls().to_dict()
        settings = {key: element.get(key, defaults[key]) for key in defaults if key != "type"}
        settings["watershed_polygon"] = _polygon_from_dict(settings["watershed_polygon"])
        settings["domain_polygon"] = _polygon_from_dict(settings["domain_polygon"])
        analyzer = cls(**settings)
        record = element.get("arrival_model")
        if record:
            from stochastics.transposition.arrivals import arrival_model_from_provenance

            analyzer.arrival_model = arrival_model_from_provenance(
                dict(record["provenance"]), rate=float(record["mean"]), record_counts=record.get("record_counts"),
                water_years=record.get("water_years"))
        return analyzer

    def __repr__(self) -> str:
        """Return a short description: strata, events, years, seed and binding state."""
        bound = "bound" if self._catalog is not None and self._placement_region is not None else "unbound"
        return (f"StormTranspositionAnalyzer(strata_count={self._strata_count}, "
                f"events_per_stratum={self._events_per_stratum}, synthetic_years={self._synthetic_years}, "
                f"prng_seed={self._prng_seed}, {bound})")


# --------------------------------------------------------------------------------------------
# The functional surface (keyword builders and dictionary results)
# --------------------------------------------------------------------------------------------

def create_analyzer(catalog: StormCatalog, watershed_mask: CellWeightMask, domain_mask: CellWeightMask,
                    placement_region: ValidPlacementRegion | None = None, *, basin_hit_probability: float = 1.0,
                    strata_count: int = 1, events_per_stratum: int = 10000, synthetic_years: int = 10000,
                    min_annual_aep: float = 1e-4, max_annual_aep: float = 0.5, aep_grid_nodes: int = 200,
                    alpha_level_count: int = 25, minimum_basin_depth: float = 0.0,
                    flat_tail_slope_tolerance: float = 0.01, seed: int = 12345, max_degree_of_parallelism: int = -1,
                    expected_fingerprint: str | None = None,
                    require_fingerprint_match: bool = False) -> StormTranspositionAnalyzer:
    """Create a ``StormTranspositionAnalyzer`` bound to a catalog and geometry.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The storm catalog.
    watershed_mask : stochastics.geometry.CellWeightMask
        The rasterized watershed on the catalog grid.
    domain_mask : stochastics.geometry.CellWeightMask
        The rasterized transposition domain on the catalog grid (its area is the diagnostics' domain area).
    placement_region : stochastics.geometry.ValidPlacementRegion, optional
        Precomputed valid placements; None computes the region from the two masks.
    basin_hit_probability : float, default 1.0
        The thinning probability ``p`` in (0, 1]; keep 1 for spatial catalogs.
    strata_count : int, default 1
        The number of depth-rank strata of the per-storm read.
    events_per_stratum : int, default 10000
        The storm events sampled per stratum by the per-storm read.
    synthetic_years : int, default 10000
        The record length of the annual-maximum read, in years.
    min_annual_aep : float, default 1e-4
        The smallest annual AEP of the reporting grid.
    max_annual_aep : float, default 0.5
        The largest annual AEP of the reporting grid.
    aep_grid_nodes : int, default 200
        The number of log-spaced nodes of the AEP grid.
    alpha_level_count : int, default 25
        The number of depth levels of the overlap diagnostic.
    minimum_basin_depth : float, default 0.0
        The depth below which per-storm events count as non-exceeding (0 disables the threshold).
    flat_tail_slope_tolerance : float, default 0.01
        The slope tolerance of the flat-tail onset.
    seed : int, default 12345
        The master seed every sampling stream is derived from.
    max_degree_of_parallelism : int, default -1
        Kept for the configuration round trip; the analyzer runs serially.
    expected_fingerprint : str, optional
        The content fingerprint of the catalog this configuration expects.
    require_fingerprint_match : bool, default False
        True makes a fingerprint mismatch a binding error instead of a validation warning.

    Returns
    -------
    StormTranspositionAnalyzer
        The configured analyzer with the catalog and geometry bound.

    Raises
    ------
    RuntimeError
        If ``require_fingerprint_match`` is True and the fingerprint differs from the catalog's.
    ValueError
        If a mask or the region lives on a grid other than the catalog grid.
    """
    analyzer = StormTranspositionAnalyzer(
        strata_count=strata_count, events_per_stratum=events_per_stratum, synthetic_years=synthetic_years,
        basin_hit_probability=basin_hit_probability, min_annual_aep=min_annual_aep, max_annual_aep=max_annual_aep,
        aep_grid_nodes=aep_grid_nodes, alpha_level_count=alpha_level_count, minimum_basin_depth=minimum_basin_depth,
        flat_tail_slope_tolerance=flat_tail_slope_tolerance, prng_seed=seed,
        max_degree_of_parallelism=max_degree_of_parallelism, expected_content_fingerprint=expected_fingerprint,
        require_fingerprint_match=require_fingerprint_match)
    analyzer.bind_storm_catalog(catalog)
    analyzer.bind_geometry(watershed_mask, domain_mask, placement_region)
    return analyzer


def diagnostics_to_dict(diagnostics: CredibleRangeDiagnostics) -> dict[str, Any]:
    """Convert a diagnostics table into its published dictionary (``CredibleRangeDiagnostics.to_dict``).

    Parameters
    ----------
    diagnostics : CredibleRangeDiagnostics
        The diagnostics from ``compute_diagnostics`` or a run result.

    Returns
    -------
    dict
        The diagnostic values: ``basin_area``, ``domain_area``, ``p_hit_geometric``, ``record_years``,
        ``storm_count``, ``arrival_rate``, ``arrival_rate_source``, ``exposure_sum``, ``rate_coherence_delta``,
        ``basin_rate``, ``max_storm_exposure_years``, ``aep_min_point``, ``t_cap_point``, ``t_cap_weighted``,
        ``t_cap_exposure_window``, ``weighted_floor_aep``, ``c_geom``, ``c_geom_storm``, ``c_geom_placement``,
        ``per_storm_best_depths``, ``per_storm_best_placements``, ``per_storm_valid_placement_counts``,
        ``point_depth_max``, ``point_depth_max_storm``, ``alpha_levels``, ``alpha_values``,
        ``alpha_qualifying_storm_counts``, ``beta_ceiling_mean``, ``beta_ceiling_median``,
        ``beta_ceiling_lower05``, ``beta_ceiling_upper95``, ``flat_tail_onset_aep``, ``flat_tail_slope_tolerance``,
        ``content_fingerprint``, ``master_seed``, ``grid_crs_token``, ``grid_rows`` and ``grid_columns``.
    """
    if not isinstance(diagnostics, CredibleRangeDiagnostics):
        raise TypeError(f"diagnostics must be a CredibleRangeDiagnostics; got {type(diagnostics).__name__}.")
    return diagnostics.to_dict()


def result_to_dict(result: StormTranspositionAnalyzerResult) -> dict[str, Any]:
    """Convert a run result into its published dictionary (``StormTranspositionAnalyzerResult.to_dict``).

    Parameters
    ----------
    result : StormTranspositionAnalyzerResult
        A result of ``StormTranspositionAnalyzer.run``.

    Returns
    -------
    dict
        The result values: ``annual_aep_grid``, ``per_storm_depths``, ``per_storm_annual_aep_se``, ``ams_depths``,
        ``ams_clamp_flags``, ``sorted_annual_maxima``, ``max_annual_maximum``, ``zero_hit_year_count``,
        ``synthetic_years``, ``basin_rate``, ``max_estimable_annual_aep``, ``events_per_stratum``,
        ``stratum_masses``, ``stratum_raw_weight_means``, ``stratum_effective_sample_sizes``,
        ``stratum_max_weight_shares``, ``run_level_effective_sample_size``, ``skipped_event_mass`` and
        ``diagnostics`` (the dictionary of ``diagnostics_to_dict``).
    """
    if not isinstance(result, StormTranspositionAnalyzerResult):
        raise TypeError(f"result must be a StormTranspositionAnalyzerResult; got {type(result).__name__}.")
    return result.to_dict()


def run_analyzer(analyzer: StormTranspositionAnalyzer) -> dict[str, Any]:
    """Run both frequency reads of a bound analyzer and return the result as a dictionary.

    Parameters
    ----------
    analyzer : StormTranspositionAnalyzer
        A bound analyzer, from ``create_analyzer`` or built directly.

    Returns
    -------
    dict
        The run results keyed as ``result_to_dict`` describes.

    Raises
    ------
    RuntimeError
        If ``analyzer.validate()`` reports an error.
    """
    if not isinstance(analyzer, StormTranspositionAnalyzer):
        raise TypeError(f"analyzer must be a StormTranspositionAnalyzer; got {type(analyzer).__name__}.")
    return analyzer.run().to_dict()


def compute_diagnostics(analyzer: StormTranspositionAnalyzer) -> dict[str, Any]:
    """Compute the credible-range diagnostics of a bound analyzer without running it.

    Parameters
    ----------
    analyzer : StormTranspositionAnalyzer
        A bound analyzer.

    Returns
    -------
    dict
        The diagnostics keyed as ``diagnostics_to_dict`` describes (``flat_tail_onset_aep`` is NaN).

    Raises
    ------
    RuntimeError
        If no catalog or geometry is bound.
    """
    if not isinstance(analyzer, StormTranspositionAnalyzer):
        raise TypeError(f"analyzer must be a StormTranspositionAnalyzer; got {type(analyzer).__name__}.")
    return analyzer.compute_diagnostics().to_dict()


def calibrate_arrival_rate(analyzer: StormTranspositionAnalyzer, anchor_return_periods: Sequence[float],
                           anchor_depths: Sequence[float], *, simulated_hits: int = 100000,
                           verification_years: int = 10000, seed: int = 12345, method: str = "ExactEnumeration",
                           exceedance_convention: str = "Strict", critical_duration_hours: float | None = None,
                           depth_units: str = "catalog-depth-unit", anchor_source_identity: str = "caller-supplied",
                           prepared_depths: Any | None = None) -> tuple[ArrivalRateCalibration, dict[str, Any]]:
    """Calibrate the storm arrival rate to observed basin-depth quantiles.

    Each anchor pairs a return period ``T`` with the observed basin-average depth ``Q_T``; the
    calibration estimates the severity ``pi_u`` of each anchor (exactly, or from simulated hits) and
    back-solves ``-log(1 - 1/T) = rate * p * pi_u``; the calibrated rate is the median of the
    feasible anchors. See ``stochastics.transposition.rate.ArrivalRateCalibrator``.

    Parameters
    ----------
    analyzer : StormTranspositionAnalyzer
        The bound analyzer whose catalog, geometry and ``basin_hit_probability`` define the sampling model.
    anchor_return_periods : array_like
        The anchor return periods ``T`` in years, each above 1.
    anchor_depths : array_like
        The observed anchor depths ``Q_T``, parallel to the periods, each positive.
    simulated_hits : int, default 100000
        The Monte Carlo hits (unused by exact enumeration).
    verification_years : int, default 10000
        The Monte Carlo verification years (unused by exact enumeration).
    seed : int, default 12345
        The calibration master seed.
    method : {"ExactEnumeration", "MonteCarlo", "exact_enumeration", "monte_carlo"}, default "ExactEnumeration"
        The severity evaluation.
    exceedance_convention : {"Strict", "Inclusive", "strict", "inclusive"}, default "Strict"
        Whether depths tied with an anchor count toward its severity.
    critical_duration_hours : float, optional
        The rolling peak duration; None uses whole-block depths.
    depth_units : str, default "catalog-depth-unit"
        The declared common unit of the catalog and the anchors (identity only).
    anchor_source_identity : str, default "caller-supplied"
        The observed record's identity (identity only).
    prepared_depths : stochastics.transposition.TranspositionDepthTable, optional
        A matching depth table to reuse for exact calibration.

    Returns
    -------
    calibration : stochastics.transposition.rate.ArrivalRateCalibration
        The frozen calibration record.
    summary : dict
        The record's values: ``lambda_hat``, ``catalog_rate``, ``catalog_fingerprint``, ``basin_hit_probability``,
        ``simulated_hits``, ``anchor_return_periods``, ``anchor_depths``, ``anchor_severities``,
        ``anchor_relative_standard_errors``, ``anchor_rates``, ``anchor_feasible``, ``anchor_rate_spread``,
        ``verification_return_periods``, ``verification_residuals``, ``verification_years``, ``messages``,
        ``record`` (the JSON record dictionary), ``method`` and ``exceedance_convention`` (the reference names),
        ``critical_duration_hours``, ``depth_units``, ``anchor_source_identity``, ``context_fingerprint``,
        ``evaluated_pair_count`` and ``anchor_aep_residuals``.

    Raises
    ------
    ValueError
        If the anchor arrays are not one-dimensional or a method or convention is unknown.
    RuntimeError
        If the calibrator or the analyzer fails validation, or an anchor is infeasible or has zero severity.
    """
    periods = np.asarray(anchor_return_periods, dtype=np.float64)
    depths = np.asarray(anchor_depths, dtype=np.float64)
    if periods.ndim != 1 or depths.ndim != 1:
        raise ValueError("anchor_return_periods and anchor_depths must be one-dimensional.")
    calibrator = ArrivalRateCalibrator(
        anchor_return_periods=periods, anchor_depths=depths, simulated_hits=simulated_hits,
        verification_years=verification_years, prng_seed=seed, method=method,
        exceedance_convention=exceedance_convention, critical_duration_hours=critical_duration_hours,
        depth_units=depth_units, anchor_source_identity=anchor_source_identity)
    calibration = calibrator.calibrate(analyzer, prepared_depths)
    summary = {
        "lambda_hat": calibration.calibrated_rate,
        "catalog_rate": calibration.catalog_arrival_rate,
        "catalog_fingerprint": calibration.catalog_fingerprint,
        "basin_hit_probability": calibration.basin_hit_probability,
        "simulated_hits": calibration.simulated_hits,
        "anchor_return_periods": np.array(calibration.anchor_return_periods),
        "anchor_depths": np.array(calibration.anchor_depths),
        "anchor_severities": np.array(calibration.anchor_severities),
        "anchor_relative_standard_errors": np.array(calibration.anchor_relative_standard_errors),
        "anchor_rates": np.array(calibration.anchor_rates),
        "anchor_feasible": np.array(calibration.anchor_feasible),
        "anchor_rate_spread": calibration.anchor_rate_spread,
        "verification_return_periods": np.array(calibration.verification_return_periods),
        "verification_residuals": np.array(calibration.verification_residuals),
        "verification_years": calibration.verification_years,
        "messages": list(calibration.messages),
        "record": calibration.to_dict(),
        "method": calibration.method_name,
        "exceedance_convention": calibration.exceedance_convention_name,
        "critical_duration_hours": calibration.critical_duration_hours,
        "depth_units": calibration.depth_units,
        "anchor_source_identity": calibration.anchor_source_identity,
        "context_fingerprint": calibration.context_fingerprint,
        "evaluated_pair_count": calibration.evaluated_pair_count,
        "anchor_aep_residuals": np.array(calibration.anchor_aep_residuals),
    }
    return calibration, summary
