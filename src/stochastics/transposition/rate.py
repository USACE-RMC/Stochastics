"""The Poisson-GPD rate mapping and the storm-arrival-rate calibrator, in pure Python.

A Python implementation of ``PoissonGpdMapping``, ``ArrivalRateCalibrator`` and ``ArrivalRateCalibration`` of
the ``StormTransposition``.

The mapping is the exact Madsen Poisson-GPD to GEV annual-maximum law and its inverse: a marked
Poisson process with rate ``lambda_eff`` and exceedances ``GPD(sigma, xi)`` over the threshold ``u``
has the GEV annual maximum with scale ``sigma lambda_eff^xi``, location ``u + sigma expm1(xi log lambda_eff) / xi``
and shape ``xi`` (the hydrologic sign, positive for a heavy tail; Numerics' κ is ``-xi``), evaluated by
``GeneralizedExtremeValue.FromPoissonGeneralizedPareto``, and inverted with the shape kept by
``GeneralizedPareto.FromPoissonGeneralizedExtremeValue``; ``shift_gev_rate`` recomposes a GEV
fitted at one rate to another through that shape-preserving inverse and the forward map. The
annualization of a per-storm exceedance probability is ``AEP = 1 - exp(-lambda_basin p)`` (the compensated ``Tools.Expm1`` below an
intensity of 1e-4, .NET's plain ``exp(x) - 1`` above it), its inverse ``-log1p(-AEP) / lambda_basin``
(``Tools.Log1p``), and the delta-method standard error ``lambda exp(-lambda p) SE_p``.

The calibrator anchors the arrival rate to observed basin-scale rainfall quantiles: for each anchor
``(T, Q_T)`` the observed exceedance rate ``-log(1 - 1/T)`` equals ``lambda p pi_u`` with ``pi_u``
the conditional probability a basin hit exceeds ``Q_T``, evaluated exactly on the nominal pair measure
(``"exact_enumeration"``, through ``TranspositionDepthTable.survival``) or on ``M`` simulated hits
(``"monte_carlo"``: exposure-weighted storm draws and uniform placements from the
``"CalibrationStorms"`` and ``"CalibrationPlacements"`` streams of the calibration seed, with the
binomial relative standard error). The calibrated rate is the median of the per-anchor back-solves;
an anchor whose observed rate reaches the catalog's basin rate lies below the model floor and
rejects the calibration, a severity at or above ``INTERIOR_SEVERITY_THRESHOLD`` warns, and a
calibrated rate above the catalog's own warns (calibrate downward only). The verification reads
the anchors' quantiles off an annual-maximum series at the calibrated rate: exact calibration reads
the generalized-inverse quantiles of the pair measure; Monte Carlo calibration simulates
``verification_years`` through an analyzer clone bound to the calibrated catalog at the
``"CalibrationVerification"`` seed (whole-block depths) or through its own Poisson loop over the
``"CalibrationVerificationHitCounts"``, ``"...Storms"`` and ``"...Placements"`` streams (a
critical duration).

The frozen ``ArrivalRateCalibration`` record replaces the reference XML artifact with a JSON record
(``stochastics.transposition.arrival-rate-calibration`` 1.0, ``to_dict``/``from_dict``); its context
fingerprint, which binds the catalog, the geometry, the duration, the anchors, the units and the
source identity, reproduces the reference SHA-256 of the ``CalibrationContext`` XML text byte for byte (the
``G17`` number text of ``SerializationUtilities.FormatDouble``), so a record calibrated by either
implementation applies on the other. Argument errors raise ``ValueError`` or ``TypeError`` and the
.NET ``InvalidOperationException`` is ``RuntimeError``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stochastics._dotnet import format_double
from stochastics._dotnet.netmath import _net_max
from stochastics.catalog._messages import dotnet_fixed, dotnet_number
from stochastics.catalog.catalog import StormCatalog
from pynumerics.distributions import GeneralizedExtremeValue, GeneralizedPareto, Poisson
from pynumerics.mathematics import expm1, log1p
from stochastics.random import MersenneTwister, derive_seed
from stochastics.transposition.arrivals import require_poisson
from stochastics.transposition.depth_table import EXCEEDANCE_CONVENTIONS, TranspositionDepthTable, context_fingerprint
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.patterns import find_peak
from stochastics.transposition.selection import build_selection_table, sample_placement, search_cumulative

__all__ = [
    "CALIBRATION_CONTRACT",
    "CALIBRATION_CONTRACT_VERSION",
    "CALIBRATION_METHODS",
    "INTERIOR_SEVERITY_THRESHOLD",
    "ArrivalRateCalibration",
    "ArrivalRateCalibrator",
    "annual_aep_standard_error",
    "annual_exceedance_probabilities",
    "annual_exceedance_probability",
    "gev_from_poisson_gpd",
    "max_estimable_annual_aep",
    "per_storm_exceedance_probability",
    "poisson_gpd_from_gev",
    "shift_gev_rate",
]

CALIBRATION_METHODS: tuple[str, ...] = ("exact_enumeration", "monte_carlo")
"""The severity evaluations; a token's index is the ``ArrivalRateCalibrationMethod`` value."""

INTERIOR_SEVERITY_THRESHOLD: float = 0.8
"""The severity at or above which an anchor warns that it reads the truncation-censored catalog floor."""

CALIBRATION_CONTRACT: str = "stochastics.transposition.arrival-rate-calibration"
"""The contract identifier of the frozen calibration record."""

CALIBRATION_CONTRACT_VERSION: str = "1.0"
"""The contract version ``ArrivalRateCalibration.to_dict`` writes."""

_METHOD_NAMES: dict[str, str] = {"exact_enumeration": "ExactEnumeration", "monte_carlo": "MonteCarlo"}
_CONVENTION_NAMES: dict[str, str] = {"strict": "Strict", "inclusive": "Inclusive"}


def _method_token(value: object) -> str:
    """Return the method token of a token or its member name, or raise."""
    text = str(value)
    if text in CALIBRATION_METHODS:
        return text
    for token, name in _METHOD_NAMES.items():
        if text == name:
            return token
    raise ValueError(f"method must be one of {CALIBRATION_METHODS} (or the reference names "
                     f"{tuple(_METHOD_NAMES.values())}); got {value!r}.")


def _convention_token(value: object) -> str:
    """Return the convention token of a token or its member name, or raise."""
    text = str(value)
    if text in EXCEEDANCE_CONVENTIONS:
        return text
    for token, name in _CONVENTION_NAMES.items():
        if text == name:
            return token
    raise ValueError(f"exceedance_convention must be one of {EXCEEDANCE_CONVENTIONS} (or the reference names "
                     f"{tuple(_CONVENTION_NAMES.values())}); got {value!r}.")


# --------------------------------------------------------------------------------------------
# The Poisson-GPD mapping (``PoissonGpdMapping``)
# --------------------------------------------------------------------------------------------

def _validate_rate(rate: float, name: str) -> float:
    """Return a positive finite rate, or raise naming the argument."""
    value = float(rate)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name}: The arrival rate must be a positive finite value.")
    return value


def _validate_scale(scale: float) -> float:
    """Return a positive finite scale, or raise."""
    value = float(scale)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("scale: The scale must be a positive finite value.")
    return value


def _validate_finite(value: float, name: str) -> float:
    """Return a finite value, or raise naming the argument and its value."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    return number


def _validate_probability(probability: float, name: str) -> float:
    """Return a probability in [0, 1], or raise naming the argument."""
    value = float(probability)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{name}: The probability must lie in [0, 1].")
    return value


def gev_from_poisson_gpd(arrival_rate: float, threshold: float, scale: float, shape: float, *,
                         arrivals: Any = None) -> tuple[float, float, float]:
    """Map a Poisson arrival rate and GPD margin to the exact GEV annual-maximum parameters (Madsen et al., 1997).

    Parameters
    ----------
    arrival_rate : float
        The annual arrival rate of the process the GPD margin describes.
    threshold : float
        The GPD threshold ``u``.
    scale : float
        The GPD scale σ.
    shape : float
        The GPD shape ξ (hydrologic convention: positive is a heavy tail).
    arrivals : arrival model, optional
        The count law; any family but Poisson is refused (an NB-GPD annual maximum is not GEV).

    Returns
    -------
    tuple of float
        The GEV ``(location, scale, shape)`` of ``GeneralizedExtremeValue.FromPoissonGeneralizedPareto``.

    Raises
    ------
    ValueError
        If the rate or the scale is not a positive finite value, the threshold or shape is not finite, or the
        arrival model is not Poisson.

    Notes
    -----
    The map is exact for the process the margin was fitted to: ``exp(-lambda S(x))`` is the GEV CDF above the
    threshold. It does not move a margin between processes. Mapping a storm-mark GPD to a basin through the
    thinned rate ``lambda p_hit`` is exact only for a fixed-footprint (top-hat) storm; on real catalogs it
    overstated basin depths by 19 to 36 %. Fit a basin parent on basin-average depths.

    Examples
    --------
    >>> gev_from_poisson_gpd(10.0, 0.5, 0.25, 0.0)
    (1.0756462732485115, 0.25, 0.0)
    """
    require_poisson(arrivals, "The Poisson-GPD to GEV mapping")
    rate = _validate_rate(arrival_rate, "arrival_rate")
    sigma = _validate_scale(scale)
    u = _validate_finite(threshold, "threshold")
    xi = _validate_finite(shape, "shape")
    gev = GeneralizedExtremeValue.from_poisson_generalized_pareto(rate, u, sigma, -xi)
    return (gev.location, gev.scale, 0.0 - gev.shape)


def poisson_gpd_from_gev(location: float, scale: float, shape: float, arrival_rate: float, *,
                         arrivals: Any = None) -> tuple[float, float, float]:
    """Recover the GPD margin that reproduces a GEV annual maximum at an arrival rate (the inverse mapping).

    Parameters
    ----------
    location : float
        The GEV location μ.
    scale : float
        The GEV scale ψ.
    shape : float
        The GEV shape ξ (hydrologic convention).
    arrival_rate : float
        The effective annual arrival rate ``lambda_eff``.
    arrivals : arrival model, optional
        The count law; any family but Poisson is refused.

    Returns
    -------
    tuple of float
        The GPD ``(threshold, scale, shape)`` of ``GeneralizedPareto.FromPoissonGeneralizedExtremeValue``: the shape
        is kept, and the threshold is formed through ``expm1`` so it stays accurate as the shape approaches 0.

    Raises
    ------
    ValueError
        If the rate or the scale is not a positive finite value, the location or shape is not finite, the mapped
        margin overflows, or the arrival model is not Poisson.
    """
    require_poisson(arrivals, "The GEV to Poisson-GPD mapping")
    rate = _validate_rate(arrival_rate, "arrival_rate")
    psi = _validate_scale(scale)
    mu = _validate_finite(location, "location")
    xi = _validate_finite(shape, "shape")
    gpd = GeneralizedPareto.from_poisson_generalized_extreme_value(rate, mu, psi, -xi)
    return (gpd.location, gpd.scale, 0.0 - gpd.shape)


def shift_gev_rate(location: float, scale: float, shape: float, from_rate: float,
                   to_rate: float, *, arrivals: Any = None) -> tuple[float, float, float]:
    """Recompose a GEV fitted at one arrival rate to the GEV at another through the invariant GPD margin.

    Parameters
    ----------
    location : float
        The GEV location fitted at ``from_rate``.
    scale : float
        The GEV scale fitted at ``from_rate``.
    shape : float
        The GEV shape ξ (hydrologic convention).
    from_rate : float
        The arrival rate the GEV was fitted at.
    to_rate : float
        The target arrival rate.
    arrivals : arrival model, optional
        The count law; any family but Poisson is refused (the λ-shift recomposes a Poisson-GPD GEV).

    Returns
    -------
    tuple of float
        The GEV ``(location, scale, shape)`` at the target rate.

    Raises
    ------
    ValueError
        If either rate or the scale is not a positive finite value, the location or shape is not finite, the
        mapped margin overflows, or the arrival model is not Poisson.
    """
    require_poisson(arrivals, "ShiftGevRate")
    threshold, gpd_scale, gpd_shape = poisson_gpd_from_gev(location, scale, shape, from_rate)
    return gev_from_poisson_gpd(to_rate, threshold, gpd_scale, gpd_shape)


def annual_exceedance_probability(basin_rate: float, per_storm_exceedance: float) -> float:
    """Annualize a per-storm exceedance probability under Poisson arrivals: ``1 - exp(-lambda_basin p)``.

    Parameters
    ----------
    basin_rate : float
        The annualizing rate ``lambda_basin`` in events per year.
    per_storm_exceedance : float
        The per-storm exceedance probability in [0, 1].

    Returns
    -------
    float
        The annual exceedance probability.

    Raises
    ------
    ValueError
        If the rate is not positive finite or the probability lies outside [0, 1].

    Examples
    --------
    >>> annual_exceedance_probability(2.0, 0.5)
    0.6321205588285577
    """
    rate = _validate_rate(basin_rate, "basin_rate")
    p = _validate_probability(per_storm_exceedance, "per_storm_exceedance")
    intensity = rate * p
    if intensity < 1e-4:
        return -expm1(-intensity)
    return -(math.exp(-intensity) - 1.0)


def annual_exceedance_probabilities(basin_rate: float, per_storm_exceedances: Any) -> np.ndarray:
    """Annualize an array of per-storm exceedance probabilities, bit for bit ``annual_exceedance_probability``.

    The intensities below 1e-4 cross into ``Tools.Expm1`` in one list call (each element is the scalar
    member's value); the others take the scalar function's own ``math.exp`` expression element by element.

    Parameters
    ----------
    basin_rate : float
        The annualizing rate ``lambda_basin`` in events per year.
    per_storm_exceedances : array_like
        Per-storm exceedance probabilities in [0, 1].

    Returns
    -------
    numpy.ndarray
        The annual exceedance probabilities, shaped like the input.

    Raises
    ------
    ValueError
        If the rate is not positive finite or a probability lies outside [0, 1] (the scalar function's error,
        for the first invalid probability).

    Examples
    --------
    >>> annual_exceedance_probabilities(2.0, [0.5, 1e-6]).tolist()
    [0.6321205588285577, 1.999998000001333e-06]
    """
    p = np.asarray(per_storm_exceedances, dtype=np.float64)
    flat = p.ravel()
    if flat.size == 0:
        return np.array(flat, dtype=np.float64).reshape(p.shape)
    rate = _validate_rate(basin_rate, "basin_rate")
    if not bool(np.all(np.isfinite(flat) & (flat >= 0.0) & (flat <= 1.0))):
        return np.array([annual_exceedance_probability(rate, float(v)) for v in flat], dtype=np.float64).reshape(p.shape)
    intensity = rate * flat
    out = np.empty(intensity.size)
    small = intensity < 1e-4
    if small.any():
        out[small] = -np.asarray(expm1(-intensity[small]), dtype=np.float64)
    out[~small] = [-(math.exp(-v) - 1.0) for v in intensity[~small].tolist()]
    return out.reshape(p.shape)


def per_storm_exceedance_probability(basin_rate: float, annual_exceedance_probability: float) -> float:
    """Invert the annualization: ``-log1p(-AEP) / lambda_basin``.

    Parameters
    ----------
    basin_rate : float
        The annualizing rate ``lambda_basin`` in events per year.
    annual_exceedance_probability : float
        The annual exceedance probability in [0, 1).

    Returns
    -------
    float
        The per-storm exceedance probability (the algebraic inverse, above 1 for an annual AEP above
        ``max_estimable_annual_aep``).

    Raises
    ------
    ValueError
        If the rate is not positive finite or the probability lies outside [0, 1).
    """
    rate = _validate_rate(basin_rate, "basin_rate")
    aep = float(annual_exceedance_probability)
    if not math.isfinite(aep) or aep < 0.0 or aep >= 1.0:
        raise ValueError("annual_exceedance_probability: The annual exceedance probability must lie in [0, 1).")
    return -log1p(-aep) / rate


def annual_aep_standard_error(basin_rate: float, per_storm_exceedance: float, per_storm_standard_error: float) -> float:
    """Return the delta-method standard error of the annualized AEP, ``lambda exp(-lambda p) SE_p``.

    Parameters
    ----------
    basin_rate : float
        The annualizing rate ``lambda_basin`` in events per year.
    per_storm_exceedance : float
        The per-storm exceedance probability in [0, 1].
    per_storm_standard_error : float
        The Monte Carlo standard error of the per-storm probability (non-negative).

    Returns
    -------
    float
        The standard error of the annual exceedance probability.

    Raises
    ------
    ValueError
        If the rate is not positive finite, the probability lies outside [0, 1], or the error is negative or not finite.
    """
    rate = _validate_rate(basin_rate, "basin_rate")
    p = _validate_probability(per_storm_exceedance, "per_storm_exceedance")
    se = float(per_storm_standard_error)
    if not math.isfinite(se) or se < 0.0:
        raise ValueError("per_storm_standard_error: The per-storm standard error must be a non-negative finite value.")
    return rate * math.exp(-rate * p) * se


def max_estimable_annual_aep(basin_rate: float) -> float:
    """Return the largest annual AEP the annualization can produce, ``1 - exp(-lambda_basin)``.

    Parameters
    ----------
    basin_rate : float
        The annualizing rate ``lambda_basin`` in events per year.

    Returns
    -------
    float
        The maximum estimable annual AEP.

    Raises
    ------
    ValueError
        If the rate is not a positive finite value.
    """
    rate = _validate_rate(basin_rate, "basin_rate")
    return annual_exceedance_probability(rate, 1.0)


# --------------------------------------------------------------------------------------------
# The calibration record (``ArrivalRateCalibration``)
# --------------------------------------------------------------------------------------------

def _frozen_floats(values: object, name: str) -> np.ndarray:
    """Return a read-only one-dimensional float64 copy."""
    array = np.array(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {array.shape}.")
    array.flags.writeable = False
    return array


def _frozen_bools(values: object, name: str) -> np.ndarray:
    """Return a read-only one-dimensional boolean copy."""
    array = np.array(values, dtype=bool)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {array.shape}.")
    array.flags.writeable = False
    return array


@dataclass(frozen=True, eq=False)
class ArrivalRateCalibration:
    """One frozen storm-arrival-rate calibration record (``ArrivalRateCalibration``).

    The calibrated rate with its per-anchor back-solves, severities and binomial standard errors, the
    anchor-feasibility flags, the verification residuals, the messages and the provenance that
    reproduces it. ``apply_to`` derives a catalog carrying the rate under ``"calibrated"`` provenance;
    ``to_dict`` and ``from_dict`` are the JSON record (contract ``CALIBRATION_CONTRACT`` 1.0).

    Parameters
    ----------
    calibrated_rate : float
        The calibrated arrival rate (the median of the feasible per-anchor back-solves), in storms per year.
    catalog_arrival_rate : float
        The catalog's own operative arrival rate at calibration time.
    catalog_fingerprint : str
        The original input catalog's content fingerprint at calibration time, before applying the new rate.
    basin_hit_probability : float
        The thinning probability ``p`` the back-solve used.
    simulated_hits : int
        The number of simulated basin hits (0 for exact enumeration).
    prng_seed : int
        The calibration seed.
    anchor_return_periods : numpy.ndarray
        The anchor return periods ``T``.
    anchor_depths : numpy.ndarray
        The observed anchor depths ``Q_T``.
    anchor_severities : numpy.ndarray
        The per-anchor severities ``pi_u``.
    anchor_relative_standard_errors : numpy.ndarray
        The per-anchor binomial relative standard errors of the back-solved rates (0 for exact enumeration).
    anchor_rates : numpy.ndarray
        The per-anchor back-solved rates.
    anchor_feasible : numpy.ndarray
        The per-anchor feasibility flags (all True for a new calibration).
    verification_return_periods : numpy.ndarray
        The verification read return periods.
    verification_residuals : numpy.ndarray
        The verification residuals (the quantile read minus the anchor depth).
    verification_years : int
        The verification run length in years (0 for exact enumeration).
    messages : tuple of str
        The feasibility and diagnostic messages.
    method : str, default "monte_carlo"
        The severity evaluation token.
    exceedance_convention : str, default "strict"
        The anchor tie convention token.
    critical_duration_hours : float or None, default None
        The critical duration, or None for whole-block depths.
    depth_units : str, default "catalog-depth-unit"
        The declared depth unit.
    anchor_source_identity : str, default "caller-supplied"
        The observed source identity.
    context_fingerprint : str, default ""
        The complete calibration context identity.
    evaluated_pair_count : int, default 0
        The number of pairs evaluated by exact enumeration.
    anchor_aep_residuals : numpy.ndarray, optional
        The model AEP minus the observed AEP at each anchor.
    arrival_model : mapping, optional
        The provenance of a non-Poisson arrival model at the calibrated basin rate (None for Poisson, which writes
        nothing new to the record).
    """

    calibrated_rate: float
    catalog_arrival_rate: float
    catalog_fingerprint: str
    basin_hit_probability: float
    simulated_hits: int
    prng_seed: int
    anchor_return_periods: np.ndarray
    anchor_depths: np.ndarray
    anchor_severities: np.ndarray
    anchor_relative_standard_errors: np.ndarray
    anchor_rates: np.ndarray
    anchor_feasible: np.ndarray
    verification_return_periods: np.ndarray
    verification_residuals: np.ndarray
    verification_years: int
    messages: tuple[str, ...]
    method: str = "monte_carlo"
    exceedance_convention: str = "strict"
    critical_duration_hours: float | None = None
    depth_units: str = "catalog-depth-unit"
    anchor_source_identity: str = "caller-supplied"
    context_fingerprint: str = ""
    evaluated_pair_count: int = 0
    anchor_aep_residuals: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    arrival_model: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        """Freeze the arrays as read-only copies and normalize the tokens."""
        for name in ("anchor_return_periods", "anchor_depths", "anchor_severities", "anchor_relative_standard_errors",
                     "anchor_rates", "verification_return_periods", "verification_residuals", "anchor_aep_residuals"):
            object.__setattr__(self, name, _frozen_floats(getattr(self, name), name))
        object.__setattr__(self, "anchor_feasible", _frozen_bools(self.anchor_feasible, "anchor_feasible"))
        object.__setattr__(self, "messages", tuple(str(m) for m in self.messages))
        object.__setattr__(self, "method", _method_token(self.method))
        object.__setattr__(self, "exceedance_convention", _convention_token(self.exceedance_convention))
        duration = self.critical_duration_hours
        object.__setattr__(self, "critical_duration_hours", None if duration is None else float(duration))

    @property
    def method_name(self) -> str:
        """The ``ArrivalRateCalibrationMethod`` member name of ``method``."""
        return _METHOD_NAMES[self.method]

    @property
    def exceedance_convention_name(self) -> str:
        """The ``ExceedanceConvention`` member name of ``exceedance_convention``."""
        return _CONVENTION_NAMES[self.exceedance_convention]

    @property
    def anchor_rate_spread(self) -> float:
        """The across-anchor spread ``(max - min) / calibrated_rate`` of the finite feasible rates (NaN with none)."""
        low = math.inf
        high = -math.inf
        feasible = 0
        for i in range(self.anchor_rates.size):
            rate = float(self.anchor_rates[i])
            if not bool(self.anchor_feasible[i]) or not math.isfinite(rate):
                continue
            low = min(low, rate)
            high = max(high, rate)
            feasible += 1
        return (high - low) / self.calibrated_rate if feasible > 0 and self.calibrated_rate > 0.0 else math.nan

    def apply_to(self, target: Any, settings: ArrivalRateCalibrator | None = None) -> StormCatalog:
        """Apply the frozen calibration: a catalog carrying the rate under ``"calibrated"`` provenance.

        Parameters
        ----------
        target : stochastics.catalog.StormCatalog or stochastics.transposition.analyzer.StormTranspositionAnalyzer
            The catalog to apply the calibration to, or (with ``settings``) a bound analyzer whose whole
            calibration context must match this record's fingerprint.
        settings : ArrivalRateCalibrator, optional
            The anchor, method, duration, units and source settings, for the context-checked form.

        Returns
        -------
        stochastics.catalog.StormCatalog
            The derived catalog (storms and grids shared by reference).

        Raises
        ------
        TypeError
            If the target is None or of the wrong type.
        RuntimeError
            If the catalog's fingerprint differs from the record's, or the context differs.
        """
        if settings is None:
            if not isinstance(target, StormCatalog):
                raise TypeError("The catalog cannot be None." if target is None
                                else f"target must be a StormCatalog; got {type(target).__name__}.")
            if target.content_fingerprint.lower() != self.catalog_fingerprint.lower():
                raise RuntimeError(f"The catalog fingerprint {target.content_fingerprint} does not match the "
                                   f"calibration's {self.catalog_fingerprint}; a frozen calibration applies only to the "
                                   "catalog it was computed on.")
            return target.with_arrival_rate(self.calibrated_rate, "calibrated")
        from stochastics.transposition.analyzer import StormTranspositionAnalyzer

        if not isinstance(target, StormTranspositionAnalyzer):
            raise TypeError("The analyzer cannot be None." if target is None
                            else f"target must be a StormTranspositionAnalyzer; got {type(target).__name__}.")
        if not isinstance(settings, ArrivalRateCalibrator):
            raise TypeError(f"settings must be an ArrivalRateCalibrator; got {type(settings).__name__}.")
        if not self.context_fingerprint or self.context_fingerprint != settings.create_context_fingerprint(target):
            raise RuntimeError("Calibration context differs: catalog, geometry, duration, anchors, units, method or "
                               "source/QC changed.")
        catalog = target.catalog
        assert catalog is not None
        return self.apply_to(catalog)

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON record of the calibration (contract ``CALIBRATION_CONTRACT`` 1.0).

        Returns
        -------
        dict
            The record: the contract fields, every scalar, the arrays as lists and the messages.
        """
        return {
            "contract": CALIBRATION_CONTRACT,
            "version": CALIBRATION_CONTRACT_VERSION,
            "calibrated_rate": float(self.calibrated_rate),
            "catalog_arrival_rate": float(self.catalog_arrival_rate),
            "catalog_fingerprint": self.catalog_fingerprint,
            "basin_hit_probability": float(self.basin_hit_probability),
            "simulated_hits": int(self.simulated_hits),
            "prng_seed": int(self.prng_seed),
            "verification_years": int(self.verification_years),
            "method": self.method,
            "exceedance_convention": self.exceedance_convention,
            "critical_duration_hours": self.critical_duration_hours,
            "depth_units": self.depth_units,
            "anchor_source_identity": self.anchor_source_identity,
            "context_fingerprint": self.context_fingerprint,
            "evaluated_pair_count": int(self.evaluated_pair_count),
            "anchor_return_periods": self.anchor_return_periods.tolist(),
            "anchor_depths": self.anchor_depths.tolist(),
            "anchor_severities": self.anchor_severities.tolist(),
            "anchor_relative_standard_errors": self.anchor_relative_standard_errors.tolist(),
            "anchor_rates": self.anchor_rates.tolist(),
            "anchor_feasible": self.anchor_feasible.tolist(),
            "anchor_aep_residuals": self.anchor_aep_residuals.tolist(),
            **({"arrival_model": dict(self.arrival_model)} if self.arrival_model else {}),
            "verification_return_periods": self.verification_return_periods.tolist(),
            "verification_residuals": self.verification_residuals.tolist(),
            "messages": list(self.messages),
        }

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> ArrivalRateCalibration:
        """Restore a calibration from its JSON record.

        Parameters
        ----------
        record : mapping
            A record as ``to_dict`` writes it.

        Returns
        -------
        ArrivalRateCalibration
            The restored record.

        Raises
        ------
        TypeError
            If the record is not a mapping.
        ValueError
            If its contract or major version is not this module's.
        """
        if not isinstance(record, Mapping):
            raise TypeError("The record cannot be None." if record is None
                            else f"record must be a mapping; got {type(record).__name__}.")
        if record.get("contract") != CALIBRATION_CONTRACT:
            raise ValueError(f"record has contract {record.get('contract')!r}; expected {CALIBRATION_CONTRACT!r}.")
        version = str(record.get("version", ""))
        if version.split(".")[0] != CALIBRATION_CONTRACT_VERSION.split(".")[0]:
            raise ValueError(f"record has version {version!r}; this reader implements major version 1.")
        duration = record.get("critical_duration_hours")
        for key in ("calibrated_rate", "catalog_arrival_rate"):
            if key not in record:
                raise ValueError(f"record lacks {key!r}, which the {CALIBRATION_CONTRACT} record requires.")
        return cls(
            calibrated_rate=float(record["calibrated_rate"]),
            catalog_arrival_rate=float(record["catalog_arrival_rate"]),
            catalog_fingerprint=str(record.get("catalog_fingerprint", "")),
            basin_hit_probability=float(record.get("basin_hit_probability", 1.0)),
            simulated_hits=int(record.get("simulated_hits", 0)),
            prng_seed=int(record.get("prng_seed", 0)),
            anchor_return_periods=record.get("anchor_return_periods", []),
            anchor_depths=record.get("anchor_depths", []),
            anchor_severities=record.get("anchor_severities", []),
            anchor_relative_standard_errors=record.get("anchor_relative_standard_errors", []),
            anchor_rates=record.get("anchor_rates", []),
            anchor_feasible=record.get("anchor_feasible", []),
            verification_return_periods=record.get("verification_return_periods", []),
            verification_residuals=record.get("verification_residuals", []),
            verification_years=int(record.get("verification_years", 0)),
            messages=tuple(record.get("messages", ())),
            method=record.get("method", "monte_carlo"),
            exceedance_convention=record.get("exceedance_convention", "strict"),
            critical_duration_hours=None if duration is None else float(duration),
            depth_units=str(record.get("depth_units", "catalog-depth-unit")),
            anchor_source_identity=str(record.get("anchor_source_identity", "caller-supplied")),
            context_fingerprint=str(record.get("context_fingerprint", "")),
            evaluated_pair_count=int(record.get("evaluated_pair_count", 0)),
            anchor_aep_residuals=record.get("anchor_aep_residuals", []),
            arrival_model=record.get("arrival_model") or None,
        )


# --------------------------------------------------------------------------------------------
# The calibrator (``ArrivalRateCalibrator``)
# --------------------------------------------------------------------------------------------

def _xml_attribute(text: str) -> str:
    """Escape attribute text as the .NET XML writer does."""
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
            .replace("\r", "&#xD;").replace("\n", "&#xA;").replace("\t", "&#x9;"))


def _read_quantile(sorted_values: np.ndarray, anep: float) -> float:
    """Read one Weibull plotting-position quantile, linear in probability, holding the end values (``ReadQuantile``)."""
    years = sorted_values.size
    denominator = years + 1.0
    if anep <= 1.0 / denominator:
        return float(sorted_values[0])
    if anep >= years / denominator:
        return float(sorted_values[years - 1])
    rank = min(max(int(math.floor(anep * denominator)), 1), years - 1)
    low_position = rank / denominator
    high_position = (rank + 1) / denominator
    fraction = (anep - low_position) / (high_position - low_position)
    return float(sorted_values[rank - 1]) + (float(sorted_values[rank]) - float(sorted_values[rank - 1])) * fraction


def _median(rates: Sequence[float]) -> float:
    """Return the median of a rate list (the mean of the middle two for an even count)."""
    values = sorted(float(r) for r in rates)
    middle = len(values) // 2
    if len(values) % 2 == 1:
        return values[middle]
    return 0.5 * values[middle - 1] + 0.5 * values[middle]


class _HitSampler:
    """One-hit sampler over prepared kernels: the global exposure-weighted table and uniform placements."""

    def __init__(self, kernels: ResponseKernels, catalog: StormCatalog, duration: float | None) -> None:
        self._kernels = kernels
        self._catalog = catalog
        self._duration = duration
        self._buffer = (np.zeros(max(storm.steps for storm in catalog.storms), dtype=np.float64)
                        if duration is not None else np.zeros(0, dtype=np.float64))
        self._cumulative = build_selection_table(catalog, np.arange(len(catalog.storms), dtype=np.int64))
        self._total = float(self._cumulative[-1])

    def next_depth(self, storms_rng: MersenneTwister, placements_rng: MersenneTwister) -> float:
        """Draw one basin hit's transposed basin-average depth (whole-block or at the critical duration)."""
        storm = search_cumulative(self._cumulative, storms_rng.next_double() * self._total)
        placement = sample_placement(self._kernels.valid_placements(storm), placements_rng.next_double())
        if self._duration is None:
            return self._kernels.basin_average_depth(storm, placement, 1.0)
        self._kernels.write_basin_average_hyetograph(storm, placement, self._buffer)
        record = self._catalog.storms[storm]
        return find_peak(self._buffer[:record.steps], record.step_hours, self._duration)[0]


class ArrivalRateCalibrator:
    """The storm-arrival-rate calibrator (``ArrivalRateCalibrator``): settings, validation and the calibration.

    Parameters
    ----------
    anchor_return_periods : array_like, optional
        The anchor return periods ``T`` in years (each above 1), default ``(2, 5, 10)``.
    anchor_depths : array_like, optional
        The observed basin-scale anchor depths ``Q_T``, parallel to the periods (default empty).
    simulated_hits : int, default 100000
        The number of simulated basin hits of the Monte Carlo severity estimates.
    verification_years : int, default 10000
        The Monte Carlo verification run length in years.
    prng_seed : int, default 12345
        The calibration master seed.
    method : {"exact_enumeration", "monte_carlo"}, default "exact_enumeration"
        The severity evaluation (the reference member names are accepted too).
    exceedance_convention : {"strict", "inclusive"}, default "strict"
        How ties at an anchor depth enter the severity (the reference member names are accepted too).
    critical_duration_hours : float, optional
        The peak rainfall duration in hours; None keeps whole-block depths.
    depth_units : str, default "catalog-depth-unit"
        The declared catalog and anchor depth unit, carried in the calibration identity.
    anchor_source_identity : str, default "caller-supplied"
        The observed source, weighting and completeness identity.
    arrival_model : arrival model, optional
        A declaration of the storm-arrival count law (``stochastics.transposition.arrivals``); its family and count
        parameters are fixed and the mean is solved. The law of a calibration is the analyzer's ``arrival_model``
        (``resolve_arrival_model``): None or a Poisson model takes it, any other model must name the same law or
        the calibration is refused. A non-Poisson law is hashed into the context fingerprint, so a Poisson record
        refuses to apply to it; Poisson is the Poisson calibration bit for bit.

    Examples
    --------
    >>> calibrator = ArrivalRateCalibrator(anchor_return_periods=[5.0, 10.0], anchor_depths=[2.5, 3.5])
    >>> calibrator.validate()[0], calibrator.method
    (True, 'exact_enumeration')
    """

    def __init__(self, *, anchor_return_periods: Sequence[float] | None = (2.0, 5.0, 10.0),
                 anchor_depths: Sequence[float] | None = (), simulated_hits: int = 100000,
                 verification_years: int = 10000, prng_seed: int = 12345, method: str = "exact_enumeration",
                 exceedance_convention: str = "strict", critical_duration_hours: float | None = None,
                 depth_units: str = "catalog-depth-unit", anchor_source_identity: str = "caller-supplied",
                 arrival_model: Any = None) -> None:
        self.arrival_model = arrival_model
        self.anchor_return_periods = anchor_return_periods
        self.anchor_depths = anchor_depths
        self._simulated_hits = int(simulated_hits)
        self._verification_years = int(verification_years)
        self._prng_seed = int(prng_seed)
        self._method = _method_token(method)
        self._convention = _convention_token(exceedance_convention)
        self.critical_duration_hours = critical_duration_hours
        self.depth_units = depth_units
        self.anchor_source_identity = anchor_source_identity

    @property
    def arrival_model(self) -> Any:
        """The non-Poisson arrival model whose mean the calibration solves, or None (Poisson)."""
        return self._arrival_model

    @arrival_model.setter
    def arrival_model(self, value: Any) -> None:
        if value is not None and not hasattr(value, "anchor_mean"):
            raise TypeError(f"arrival_model must be an arrival model or None; got {type(value).__name__}.")
        self._arrival_model = None if value is None or value.is_poisson else value

    @property
    def anchor_return_periods(self) -> np.ndarray:
        """The anchor return periods ``T`` in years (the internal float64 array; a setter of None empties it)."""
        return self._periods

    @anchor_return_periods.setter
    def anchor_return_periods(self, value: Sequence[float] | None) -> None:
        array = np.zeros(0, dtype=np.float64) if value is None else np.array(value, dtype=np.float64)
        if array.ndim != 1:
            raise ValueError(f"anchor_return_periods must be one-dimensional; got shape {array.shape}.")
        self._periods = array

    @property
    def anchor_depths(self) -> np.ndarray:
        """The observed anchor depths ``Q_T`` (the internal float64 array; a setter of None empties it)."""
        return self._depths

    @anchor_depths.setter
    def anchor_depths(self, value: Sequence[float] | None) -> None:
        array = np.zeros(0, dtype=np.float64) if value is None else np.array(value, dtype=np.float64)
        if array.ndim != 1:
            raise ValueError(f"anchor_depths must be one-dimensional; got shape {array.shape}.")
        self._depths = array

    @property
    def simulated_hits(self) -> int:
        """The number of simulated basin hits behind the Monte Carlo severity estimates."""
        return self._simulated_hits

    @simulated_hits.setter
    def simulated_hits(self, value: int) -> None:
        self._simulated_hits = int(value)

    @property
    def verification_years(self) -> int:
        """The Monte Carlo verification run length in years."""
        return self._verification_years

    @verification_years.setter
    def verification_years(self, value: int) -> None:
        self._verification_years = int(value)

    @property
    def prng_seed(self) -> int:
        """The calibration master seed."""
        return self._prng_seed

    @prng_seed.setter
    def prng_seed(self, value: int) -> None:
        self._prng_seed = int(value)

    @property
    def method(self) -> str:
        """The severity evaluation token."""
        return self._method

    @method.setter
    def method(self, value: str) -> None:
        self._method = _method_token(value)

    @property
    def exceedance_convention(self) -> str:
        """The anchor tie convention token."""
        return self._convention

    @exceedance_convention.setter
    def exceedance_convention(self, value: str) -> None:
        self._convention = _convention_token(value)

    @property
    def critical_duration_hours(self) -> float | None:
        """The peak rainfall duration in hours, or None for whole-block depths."""
        return self._duration

    @critical_duration_hours.setter
    def critical_duration_hours(self, value: float | None) -> None:
        self._duration = None if value is None else float(value)

    @property
    def depth_units(self) -> str:
        """The declared depth unit."""
        return self._depth_units

    @depth_units.setter
    def depth_units(self, value: str) -> None:
        self._depth_units = "" if value is None else str(value)

    @property
    def anchor_source_identity(self) -> str:
        """The observed source identity."""
        return self._source_identity

    @anchor_source_identity.setter
    def anchor_source_identity(self, value: str) -> None:
        self._source_identity = "" if value is None else str(value)

    @property
    def method_name(self) -> str:
        """The ``ArrivalRateCalibrationMethod`` member name of ``method``."""
        return _METHOD_NAMES[self._method]

    @property
    def exceedance_convention_name(self) -> str:
        """The ``ExceedanceConvention`` member name of ``exceedance_convention``."""
        return _CONVENTION_NAMES[self._convention]

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the calibrator settings.

        Returns
        -------
        tuple
            ``(is_valid, messages)``; errors start with ``"Error: "`` and warnings with ``"Warning: "``.
        """
        messages: list[str] = []
        is_valid = True
        duration = self._duration
        if ((duration is not None and (not math.isfinite(duration) or duration <= 0.0))
                or not self._depth_units.strip() or not self._source_identity.strip()):
            is_valid = False
            messages.append("Error: Calibration method, convention, duration, units and source identity must be valid.")
        periods = self._periods
        depths = self._depths
        if periods.size == 0:
            is_valid = False
            messages.append("Error: At least one anchor return period is required.")
        if depths.size != periods.size:
            is_valid = False
            messages.append(f"Error: The anchor depths ({depths.size}) must be parallel to the anchor return periods "
                            f"({periods.size}).")
        for i in range(periods.size):
            t = float(periods[i])
            if not math.isfinite(t) or t <= 1.0:
                is_valid = False
                messages.append(f"Error: Anchor return period {i} ({dotnet_number(t)}) must be a finite value above one "
                                "year.")
        for i in range(depths.size):
            d = float(depths[i])
            if not math.isfinite(d) or d <= 0.0:
                is_valid = False
                messages.append(f"Error: Anchor depth {i} ({dotnet_number(d)}) must be a positive finite value.")
        if self._simulated_hits < 1:
            is_valid = False
            messages.append("Error: The simulated hit count must be at least 1.")
        elif self._simulated_hits < 10000:
            messages.append(f"Warning: The simulated hit count ({self._simulated_hits}) is below the 10,000-hit "
                            "guidance; severity estimates will be noisy.")
        if self._verification_years < 1:
            is_valid = False
            messages.append("Error: The verification years must be at least 1.")
        return (is_valid, messages)

    def calibrate(self, analyzer: Any, prepared_depths: TranspositionDepthTable | None = None) -> ArrivalRateCalibration:
        """Run the calibration against a bound analyzer and freeze the record.

        Parameters
        ----------
        analyzer : stochastics.transposition.analyzer.StormTranspositionAnalyzer
            The analyzer whose bound catalog, geometry and ``basin_hit_probability`` define the sampling
            model; its own seed and grid settings are not consumed.
        prepared_depths : stochastics.transposition.TranspositionDepthTable, optional
            A matching pair table to reuse for exact calibration.

        Returns
        -------
        ArrivalRateCalibration
            The frozen record.

        Raises
        ------
        TypeError
            If the analyzer is None or not a ``StormTranspositionAnalyzer``.
        RuntimeError
            If the calibrator or the analyzer fails validation, the prepared depths do not match the
            context, or an anchor is infeasible or has zero severity.
        """
        from stochastics.transposition.analyzer import StormTranspositionAnalyzer

        if not isinstance(analyzer, StormTranspositionAnalyzer):
            raise TypeError("The analyzer cannot be None." if analyzer is None
                            else f"analyzer must be a StormTranspositionAnalyzer; got {type(analyzer).__name__}.")
        self_valid, self_messages = self.validate()
        if not self_valid:
            raise RuntimeError("The calibrator configuration is invalid: "
                               + " ".join(m for m in self_messages if m.startswith("Error")))
        analyzer_valid, analyzer_messages = analyzer.validate()
        if not analyzer_valid:
            raise RuntimeError("The analyzer is not ready for calibration: "
                               + " ".join(m for m in analyzer_messages if m.startswith("Error")))
        catalog = analyzer.catalog
        assert catalog is not None
        hit_probability = analyzer.basin_hit_probability
        basin_rate = analyzer.resolve_basin_rate(catalog)
        messages: list[str] = []

        kernels = analyzer.prepare_kernels()
        if prepared_depths is not None:
            if not isinstance(prepared_depths, TranspositionDepthTable):
                raise TypeError(f"prepared_depths must be a TranspositionDepthTable; got {type(prepared_depths).__name__}.")
            if prepared_depths.context_fingerprint != context_fingerprint(kernels, self._duration):
                raise RuntimeError("Prepared depths do not match the catalog, geometry or critical duration.")
        exact: TranspositionDepthTable | None = None
        if self._method == "exact_enumeration":
            exact = prepared_depths if prepared_depths is not None else TranspositionDepthTable.create(kernels, self._duration)
        hit_depths = np.zeros(0, dtype=np.float64) if exact is not None else self._simulate_hits(catalog, kernels)

        periods = self._periods
        depths = self._depths
        anchor_count = periods.size
        severities = np.zeros(anchor_count, dtype=np.float64)
        relative_errors = np.zeros(anchor_count, dtype=np.float64)
        rates = np.zeros(anchor_count, dtype=np.float64)
        feasible = np.zeros(anchor_count, dtype=bool)
        min_anchorable_t = 1.0 / max_estimable_annual_aep(basin_rate)
        # A non-Poisson count law back-solves each anchor in closed form (negative binomial, binomial) or by a
        # monotone root (empirical, coupled) and floors at 1 / T < 1 - G_basin(0); Poisson keeps its code path.
        law = self.resolve_arrival_model(analyzer)
        basin_model = None if law is None else self._basin_model(law, basin_rate, exact, hit_depths)
        if basin_model is not None:
            min_anchorable_t = basin_model.min_anchorable_return_period
            messages.append(f"Arrival model: {basin_model.family} (fingerprint {basin_model.fingerprint()}); the anchors "
                            "are back-solved through its annual link 1 - G(1 - p S).")
        feasible_rates: list[float] = []
        inclusive = self._convention == "inclusive"
        for i in range(anchor_count):
            t = float(periods[i])
            depth = float(depths[i])
            observed_rate = -log1p(-1.0 / t)
            if exact is not None:
                severity = exact.survival(depth, self._convention)
            else:
                exceeding = int(np.count_nonzero((hit_depths > depth) | ((hit_depths == depth) if inclusive else False)))
                severity = exceeding / float(hit_depths.size)
            severities[i] = severity
            if severity <= 0.0:
                raise RuntimeError(f"Anchor {i} (T={dotnet_number(t)}, depth={dotnet_number(depth)}) has zero severity "
                                   f"under {self.method_name}/{self.exceedance_convention_name}. Check duration, units "
                                   "and catalog support; for Monte Carlo increase hits or use exact enumeration.")
            if exact is not None:
                relative_errors[i] = 0.0
            else:
                relative_errors[i] = (math.sqrt((1.0 - severity) / (hit_depths.size * severity)) if severity > 0.0
                                      else math.inf)
            if basin_model is None:
                rates[i] = observed_rate / (hit_probability * severity) if severity > 0.0 else math.inf
            else:
                if 1.0 / t >= basin_model.max_annual_aep:
                    raise RuntimeError(f"Anchor {i}, T = {dotnet_fixed(t, 3)} yr lies below the model floor; minimum "
                                       f"anchorable return period is {dotnet_fixed(min_anchorable_t, 3)} yr under the "
                                       f"{basin_model.family} arrivals. No anchors were dropped. Extend the catalog or "
                                       "explicitly revise the anchor set.")
                rates[i] = basin_model.anchor_mean(t, severity) / hit_probability
            if not math.isfinite(rates[i]) or rates[i] <= 0.0:
                raise RuntimeError(f"Anchor {i} implies an unrepresentable arrival rate. Check exposure weights, support, "
                                   "units and the hit probability.")
            if basin_model is None and observed_rate >= basin_rate:
                raise RuntimeError(f"Anchor {i}, T = {dotnet_fixed(t, 3)} yr lies below the model floor; minimum "
                                   f"anchorable return period is {dotnet_fixed(min_anchorable_t, 3)} yr. No anchors were "
                                   "dropped. Extend the catalog or explicitly revise the anchor set.")
            feasible[i] = True
            feasible_rates.append(float(rates[i]))
            if severity >= INTERIOR_SEVERITY_THRESHOLD:
                messages.append(f"Warning: Anchor T = {dotnet_fixed(t, 3)} yr reads π̂_u = {dotnet_fixed(severity, 3)} at or "
                                f"above the {dotnet_fixed(INTERIOR_SEVERITY_THRESHOLD, 2)} interior threshold; the anchor "
                                "sits near the truncation-censored catalog floor and its back-solve is biased by "
                                "censoring.")
        if not feasible_rates:
            raise RuntimeError("Every anchor is infeasible at the catalog basin rate "
                               f"λ_basin = {dotnet_fixed(basin_rate, 3)}/yr (minimum anchorable return period "
                               f"{dotnet_fixed(min_anchorable_t, 3)} yr): the catalog cannot be calibrated to these "
                               "anchors. Extend the catalog to a higher storms-per-year grade.")

        calibrated_rate = _median(feasible_rates)
        if calibrated_rate > catalog.operative_arrival_rate:
            messages.append(f"Warning: The calibrated rate λ̂ = {dotnet_fixed(calibrated_rate, 3)}/yr exceeds the "
                            f"operative catalog rate {dotnet_fixed(catalog.operative_arrival_rate, 3)}/yr. Calibrate "
                            "downward only — extend the catalog instead of raising λ.")
        spread_min = math.inf
        spread_max = -math.inf
        for rate in feasible_rates:
            if not math.isfinite(rate):
                continue
            spread_min = min(spread_min, rate)
            spread_max = max(spread_max, rate)
        if math.isfinite(spread_min) and math.isfinite(spread_max):
            messages.append(f"Across-anchor spread of λ_T: [{dotnet_fixed(spread_min, 3)}, {dotnet_fixed(spread_max, 3)}]/yr, "
                            f"relative spread {dotnet_fixed((spread_max - spread_min) / calibrated_rate, 3)} of the "
                            "median — the implied goodness-of-fit (large spread indicates catalog defects, not rate "
                            "error).")

        calibrated_model = None if basin_model is None else basin_model.with_mean(calibrated_rate * hit_probability)
        if exact is not None:
            residuals = self._exact_quantile_residuals(exact, calibrated_rate * hit_probability, calibrated_model)
        else:
            residuals = self._verify_at_rate(analyzer, catalog, kernels, calibrated_rate, calibrated_model)
        if calibrated_model is None:
            aep_residuals = np.array([annual_exceedance_probability(calibrated_rate * hit_probability,
                                                                    float(severities[i]))
                                      - 1.0 / float(periods[i]) for i in range(anchor_count)], dtype=np.float64)
        else:
            aep_residuals = np.array([float(calibrated_model.annual_aep(float(severities[i]))) - 1.0 / float(periods[i])
                                      for i in range(anchor_count)], dtype=np.float64)
        return ArrivalRateCalibration(
            calibrated_rate=calibrated_rate, catalog_arrival_rate=catalog.operative_arrival_rate,
            catalog_fingerprint=catalog.content_fingerprint, basin_hit_probability=hit_probability,
            simulated_hits=int(hit_depths.size), prng_seed=self._prng_seed,
            anchor_return_periods=periods, anchor_depths=depths, anchor_severities=severities,
            anchor_relative_standard_errors=relative_errors, anchor_rates=rates, anchor_feasible=feasible,
            verification_return_periods=periods, verification_residuals=residuals,
            verification_years=0 if exact is not None else self._verification_years, messages=tuple(messages),
            method=self._method, exceedance_convention=self._convention, critical_duration_hours=self._duration,
            depth_units=self._depth_units, anchor_source_identity=self._source_identity,
            context_fingerprint=self.create_context_fingerprint(analyzer),
            evaluated_pair_count=exact.pair_count if exact is not None else 0, anchor_aep_residuals=aep_residuals,
            arrival_model=None if calibrated_model is None else calibrated_model.provenance())

    def resolve_arrival_model(self, analyzer: Any) -> Any:
        """Return the one count law of a calibration against ``analyzer``: the analyzer's, which this one must match.

        The analyzer annualizes the calibrated rate through its own ``arrival_model``, so that law is the calibration's.
        A calibrator without a model (or with a Poisson one) takes the analyzer's; a calibrator with a model must name
        the same law (family and count parameters; the mean is solved), so a calibrated rate can never be read through
        another link than the one that solved it.

        Parameters
        ----------
        analyzer : stochastics.transposition.analyzer.StormTranspositionAnalyzer
            The bound analyzer.

        Returns
        -------
        arrival model or None
            The non-Poisson law, or None for Poisson.

        Raises
        ------
        RuntimeError
            When the calibrator and the analyzer hold different count laws.
        """
        own = self._arrival_model
        theirs = getattr(analyzer, "arrival_model", None)
        if own is None and theirs is None:
            return None
        if own is not None and (theirs is None or own.xml_text() != theirs.xml_text()):
            raise RuntimeError(
                f"The calibrator's arrival model ({own.family}) and the analyzer's "
                f"({'poisson' if theirs is None else theirs.family}) are different count laws: the analyzer "
                "annualizes the calibrated rate through its own model. Set the same model on both, or leave the "
                "calibrator's unset to take the analyzer's.")
        return theirs

    def _basin_model(self, law: Any, basin_rate: float, exact: TranspositionDepthTable | None,
                     hit_depths: np.ndarray) -> Any:
        """Return the arrival model at the basin rate; a coupled model's class masses re-read from the severity data."""
        model = law.with_mean(basin_rate)
        if model.family == "water-year-coupled":
            tail = np.array([exact.survival(float(b), "inclusive") if exact is not None
                             else float(np.count_nonzero(hit_depths >= float(b))) / float(hit_depths.size)
                             for b in model.boundaries], dtype=np.float64)
            model = model.with_class_masses(tail - np.append(tail[1:], 0.0))
        return model

    def _calibrator_xml(self) -> str:
        """Return the ``ToXElement`` text of the settings (``SaveOptions.DisableFormatting``)."""
        attributes = (f'SimulatedHits="{self._simulated_hits}" VerificationYears="{self._verification_years}" '
                      f'PRNGSeed="{self._prng_seed}" Method="{self.method_name}" '
                      f'ExceedanceConvention="{self.exceedance_convention_name}"')
        if self._duration is not None:
            attributes += f' CriticalDurationHours="{format_double(self._duration)}"'
        attributes += (f' DepthUnits="{_xml_attribute(self._depth_units)}" '
                       f'AnchorSourceIdentity="{_xml_attribute(self._source_identity)}"')
        anchors = ""
        for i in range(self._periods.size):
            anchors += f'<Anchor T="{format_double(float(self._periods[i]))}"'
            if i < self._depths.size:
                anchors += f' Depth="{format_double(float(self._depths[i]))}"'
            anchors += " />"
        if anchors:
            return f"<ArrivalRateCalibrator {attributes}>{anchors}</ArrivalRateCalibrator>"
        return f"<ArrivalRateCalibrator {attributes} />"

    def create_context_fingerprint(self, analyzer: Any) -> str:
        """Create the complete calibration binding identity (the ``CreateContextFingerprint``).

        The SHA-256 of the UTF-8 ``CalibrationContext`` XML text: the settings element, the pair
        context fingerprint of the prepared kernels at the critical duration, the hit probability and
        the domain mask's cells with their weights, every number in ``G17`` text.

        Parameters
        ----------
        analyzer : stochastics.transposition.analyzer.StormTranspositionAnalyzer
            The bound analyzer.

        Returns
        -------
        str
            The 64-character lower-case hexadecimal fingerprint.

        Raises
        ------
        TypeError
            If the analyzer is None or not a ``StormTranspositionAnalyzer``.
        RuntimeError
            If the analyzer's catalog or geometry is unbound.
        """
        from stochastics.transposition.analyzer import StormTranspositionAnalyzer

        if not isinstance(analyzer, StormTranspositionAnalyzer):
            raise TypeError("The analyzer cannot be None." if analyzer is None
                            else f"analyzer must be a StormTranspositionAnalyzer; got {type(analyzer).__name__}.")
        pairs = context_fingerprint(analyzer.prepare_kernels(), self._duration)
        domain = analyzer.domain_mask
        if domain is None:
            raise RuntimeError("Bind the transposition geometry before creating the calibration context.")
        cells = ""
        for i in range(domain.count):
            cells += f'<Cell Index="{int(domain.cell_indices[i])}" Weight="{format_double(float(domain.weights[i]))}" />'
        domain_text = f"<Domain>{cells}</Domain>" if cells else "<Domain />"
        text = (f'<CalibrationContext Pairs="{pairs}" HitProbability="{format_double(analyzer.basin_hit_probability)}">'
                f"{self._calibrator_xml()}{self._arrival_xml(analyzer)}{domain_text}</CalibrationContext>")
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _arrival_xml(self, analyzer: Any) -> str:
        """Return the resolved arrival model's ``ArrivalModel`` element text (empty for Poisson: the context is unchanged)."""
        law = self.resolve_arrival_model(analyzer)
        return "" if law is None else law.xml_text()

    def _exact_quantile_residuals(self, table: TranspositionDepthTable, rate: float,
                                  model: Any = None) -> np.ndarray:
        """Read the generalized-inverse annual quantiles of the weighted pair measure (``ExactQuantileResiduals``)."""
        depths = table.depths
        masses = table.nominal_probabilities
        order = sorted(range(depths.size), key=lambda i: (not math.isnan(float(depths[i])), float(depths[i])))
        residuals = np.zeros(self._depths.size, dtype=np.float64)
        for i in range(residuals.size):
            if model is None:
                target = 1.0 + log1p(-1.0 / float(self._periods[i])) / rate
            else:
                target = 1.0 - float(model.per_event_exceedance(1.0 / float(self._periods[i])))
            depth = 0.0
            cumulative = 0.0
            if target > 0.0:
                for pair in order:
                    cumulative += float(masses[pair])
                    depth = float(depths[pair])
                    if cumulative >= target:
                        break
            residuals[i] = depth - float(self._depths[i])
        return residuals

    def _simulate_hits(self, catalog: StormCatalog, kernels: ResponseKernels) -> np.ndarray:
        """Simulate the severity sample: exposure-weighted storm draws and uniform placements (``SimulateHits``)."""
        storms_rng = MersenneTwister(derive_seed(self._prng_seed, "CalibrationStorms"))
        placements_rng = MersenneTwister(derive_seed(self._prng_seed, "CalibrationPlacements"))
        sampler = _HitSampler(kernels, catalog, self._duration)
        depths = np.zeros(self._simulated_hits, dtype=np.float64)
        for k in range(self._simulated_hits):
            depths[k] = sampler.next_depth(storms_rng, placements_rng)
        return depths

    def _verify_at_rate(self, analyzer: Any, catalog: StormCatalog, kernels: ResponseKernels,
                        calibrated_rate: float, model: Any = None) -> np.ndarray:
        """Run the verification record at the calibrated rate and read the anchor residuals (``VerifyAtRate``)."""
        if model is not None and self._duration is not None:
            sampler = _HitSampler(kernels, catalog, self._duration)
            storm_rng = MersenneTwister(derive_seed(self._prng_seed, "CalibrationVerificationStorms"))
            placement_rng = MersenneTwister(derive_seed(self._prng_seed, "CalibrationVerificationPlacements"))

            def draw(count: int) -> np.ndarray:
                return np.array([sampler.next_depth(storm_rng, placement_rng) for _ in range(count)], dtype=np.float64)

            if model.family == "water-year-coupled":
                from stochastics.transposition.arrivals import coupled_year_maxima

                years, _ = coupled_year_maxima(model, self._verification_years,
                                               lambda name: derive_seed(self._prng_seed, "CalibrationVerification" + name),
                                               draw)
            else:
                count_rng = MersenneTwister(derive_seed(self._prng_seed, "CalibrationVerificationHitCounts"))
                counts = np.asarray(model.count_ppf(count_rng.next_doubles(self._verification_years)), dtype=np.int64)
                depths = draw(int(counts.sum()))
                years = np.zeros(self._verification_years, dtype=np.float64)
                np.maximum.at(years, np.repeat(np.arange(counts.size), counts), depths)
            years = np.sort(years, kind="stable")
            return np.array([_read_quantile(years, 1.0 - 1.0 / float(self._periods[i])) - float(self._depths[i])
                             for i in range(self._depths.size)], dtype=np.float64)
        if self._duration is not None:
            counts = Poisson(calibrated_rate * analyzer.basin_hit_probability)
            count_rng = MersenneTwister(derive_seed(self._prng_seed, "CalibrationVerificationHitCounts"))
            storm_rng = MersenneTwister(derive_seed(self._prng_seed, "CalibrationVerificationStorms"))
            placement_rng = MersenneTwister(derive_seed(self._prng_seed, "CalibrationVerificationPlacements"))
            sampler = _HitSampler(kernels, catalog, self._duration)
            years = np.zeros(self._verification_years, dtype=np.float64)
            for y in range(years.size):
                count = int(counts.inverse_cdf(count_rng.next_double()))
                for _ in range(count):
                    years[y] = _net_max(float(years[y]), sampler.next_depth(storm_rng, placement_rng))
            years = np.sort(years, kind="stable")
            return np.array([_read_quantile(years, 1.0 - 1.0 / float(self._periods[i])) - float(self._depths[i])
                             for i in range(self._depths.size)], dtype=np.float64)
        clone = analyzer.clone()
        clone.prng_seed = derive_seed(self._prng_seed, "CalibrationVerification")
        clone.synthetic_years = self._verification_years
        clone.expected_content_fingerprint = None
        clone.bind_storm_catalog(catalog.with_arrival_rate(calibrated_rate, "calibrated"))
        clone.bind_geometry(analyzer.watershed_mask, analyzer.domain_mask, analyzer.placement_region)
        clone.arrival_model = self._arrival_model
        maxima = clone.run().sorted_annual_maxima
        return np.array([_read_quantile(maxima, 1.0 - 1.0 / float(self._periods[i])) - float(self._depths[i])
                         for i in range(self._periods.size)], dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as a plain dictionary (``"type"`` ``"ArrivalRateCalibrator"``).

        Returns
        -------
        dict
            The settings keyed by their names, the anchors as lists.
        """
        return {
            "type": "ArrivalRateCalibrator",
            "simulated_hits": self._simulated_hits,
            "verification_years": self._verification_years,
            "prng_seed": self._prng_seed,
            "method": self._method,
            "exceedance_convention": self._convention,
            "critical_duration_hours": self._duration,
            "depth_units": self._depth_units,
            "anchor_source_identity": self._source_identity,
            "anchor_return_periods": self._periods.tolist(),
            "anchor_depths": self._depths.tolist(),
        }

    @classmethod
    def from_dict(cls, element: Mapping[str, Any]) -> ArrivalRateCalibrator:
        """Create a calibrator from its settings dictionary.

        Missing keys take the constructor's defaults, except ``method``, which reads as
        ``"monte_carlo"`` when absent: the reference element reader's legacy default, where the constructor's is
        ``"exact_enumeration"``.

        Parameters
        ----------
        element : mapping
            A dictionary as ``to_dict`` writes it.

        Returns
        -------
        ArrivalRateCalibrator
            The configured calibrator.

        Raises
        ------
        TypeError
            If the element is not a mapping.
        ValueError
            If its ``"type"`` names another class.
        """
        if not isinstance(element, Mapping):
            raise TypeError("The element cannot be None." if element is None
                            else f"element must be a mapping; got {type(element).__name__}.")
        kind = element.get("type", "ArrivalRateCalibrator")
        if kind != "ArrivalRateCalibrator":
            raise ValueError(f"element describes a {kind!r}, not an ArrivalRateCalibrator.")
        defaults = cls().to_dict()
        defaults["method"] = "monte_carlo"
        settings = {key: element.get(key, defaults[key]) for key in defaults if key != "type"}
        return cls(**settings)

    def clone(self) -> ArrivalRateCalibrator:
        """Return a copy of the calibrator (the anchor arrays copied).

        Returns
        -------
        ArrivalRateCalibrator
            The copy.
        """
        return ArrivalRateCalibrator(
            anchor_return_periods=self._periods.copy(), anchor_depths=self._depths.copy(),
            simulated_hits=self._simulated_hits, verification_years=self._verification_years, prng_seed=self._prng_seed,
            method=self._method, exceedance_convention=self._convention, critical_duration_hours=self._duration,
            depth_units=self._depth_units, anchor_source_identity=self._source_identity,
            arrival_model=self._arrival_model)

    def __repr__(self) -> str:
        """Return a short description: anchors, method and convention."""
        return (f"ArrivalRateCalibrator(anchors={self._periods.size}, method={self._method!r}, "
                f"exceedance_convention={self._convention!r}, critical_duration_hours={self._duration!r})")
