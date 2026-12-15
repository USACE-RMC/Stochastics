"""Catalog exposure of storms with real footprints, and the event-scale Beta limits at an explicit event count.

**A research reference, not the product.** The event-scale Beta here is kept to reproduce
the anchors of an unpublished research implementation. The package's Beta limits are the annual-scale order-statistic law of
``stochastics.postprocess.uncertainty.beta`` (``beta_limits_at_erl``, ``annual_beta_quantiles``); no product or
recipe reads the intervals of this module.

The module holds ``RainfallCatalogExposure``, ``RainfallCatalogExposureResult`` and
``RainfallCatalogBetaIntervals``. For storm ``i``, ``u_i(q)`` is
the share of its valid placements whose basin-average depth exceeds ``q``. With ``N`` equally weighted storms
the event survival is ``S(q) = sum u_i / N`` and the annual exceedance rate ``lambda S(q)``. The
severity-weighted hit fraction ``p_hit(q) = sum u_i**2 / sum u_i`` is the share-weighted mean share, and the
catalog holds ``(sum u_i)**2 / sum u_i**2`` independent exceedances of ``q``; both reduce exactly to the
values of an unpublished research implementation for top-hat storms. The measures depend on
shares, not on placement counts.

Source of the event-scale Beta: an unpublished research implementation (no public reference); the values reproduced
are its anchors ``serra_anchors.txt`` (``tests/fixtures/inputs/sst-forcing-uq/``, method ``serra-anchors-v3``).

The Beta intervals take the effective event count ``N_eff`` as an explicit INPUT (the
package never estimates or reports an equivalent record length, and record length is not an input here). At
return period ``T`` with basin-hit rate ``lambda_eff = lambda p_hit``: ``s = -ln(1 - 1/T) / lambda_eff``,
``p = 1 - s``, limits from ``Beta((N_eff + 1) p, (N_eff + 1)(1 - p))``, each mapped to the depth
``inf{x : S(x) <= p_hit (1 - p_limit)}`` on the exact event measure. No interval-coverage evidence exists for
catalogs of real storms, whichever hit fraction is used. Conversions of an effective count into
equivalent record years and effective exceedances are deliberately not provided.

- ``analyze`` measures the exposure from storm-placement pair depths; ``from_curve`` reuses an exact curve's
  depths and nominal masses.
- ``RainfallCatalogExposureResult.beta_intervals`` applies the reference limits.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral, Real

import numpy as np

from stochastics._dotnet import DOTNET_NAN, BinaryHash, argument_error, out_of_range, require_not_none, require_text
from pynumerics.distributions import Beta
from pynumerics.mathematics import log1p
from stochastics.uncertainty.bootstrap import binary_hash
from stochastics.uncertainty.exact_curve import (
    ExactRainfallFrequencyCurve,
    ExactRainfallMeasure,
    _ieee_divide,
    add_compensated,
    sort_with_items,
)

__all__ = [
    "BETA_COLUMNS",
    "EXPOSURE_COLUMNS",
    "METHOD_VERSION",
    "RainfallCatalogBetaIntervals",
    "RainfallCatalogExposureResult",
    "analyze",
    "from_curve",
]

METHOD_VERSION = "sst-catalog-exposure-v1"
"""The algorithm identifier bound into every exposure fingerprint (``RainfallCatalogExposure.MethodVersion``)."""

EXPOSURE_COLUMNS = ("return_period", "depth", "event_survival", "annual_exceedance_rate", "share_sum",
                    "share_square_sum", "exceeding_storms", "hit_fraction", "independent_exceedances",
                    "largest_storm_share")
"""The ten columns of ``RainfallCatalogExposureResult.copy_rows``."""

BETA_COLUMNS = ("return_period", "point", "lower", "upper", "target_probability", "effective_event_count",
                "lower_probability", "upper_probability", "hit_fraction")
"""The nine columns of ``RainfallCatalogBetaIntervals.copy_rows``."""


class RainfallCatalogBetaIntervals:
    """Immutable event-scale Beta limits at one effective event count, inverted on the exact catalog measure.

    Made by ``RainfallCatalogExposureResult.beta_intervals``. The construction is the order-statistic limits of
    an unpublished research implementation; their coverage was measured only
    on that implementation's synthetic worlds of top-hat storms, and no coverage evidence exists for catalogs of real storms,
    whichever hit fraction is used.

    Parameters
    ----------
    rows : numpy.ndarray
        ``(periods, 9)`` interval rows (``BETA_COLUMNS``).
    statuses : sequence of str
        The aligned numerical states.
    effective_event_count : float
        The effective event count the limits were computed at (an input).
    confidence_level : float
        The two-sided pointwise confidence level.
    hit_fraction_rule : str
        ``severity_weighted_at_each_depth`` or ``supplied_constant``.
    """

    COLUMNS = 9
    """The column count of ``copy_rows``."""

    QUALIFICATION_STATUS = "no_coverage_evidence_for_real_storm_catalogs"
    """The coverage scope: none for catalogs of real storms."""

    __slots__ = ("_rows", "_statuses", "_count", "_level", "_rule")

    def __init__(self, rows: np.ndarray, statuses: Sequence[str], effective_event_count: float,
                 confidence_level: float, hit_fraction_rule: str) -> None:
        self._rows = rows
        self._statuses = tuple(statuses)
        self._count = effective_event_count
        self._level = confidence_level
        self._rule = hit_fraction_rule

    @property
    def effective_event_count(self) -> float:
        """Return the effective event count ``N_eff`` the limits were computed at, in events."""
        return self._count

    @property
    def confidence_level(self) -> float:
        """Return the two-sided pointwise confidence level."""
        return self._level

    @property
    def hit_fraction_rule(self) -> str:
        """Return ``severity_weighted_at_each_depth`` or ``supplied_constant``."""
        return self._rule

    @property
    def qualification_status(self) -> str:
        """Return the coverage scope (none for catalogs of real storms)."""
        return self.QUALIFICATION_STATUS

    @property
    def statuses(self) -> tuple[str, ...]:
        """Return each period's state: ``available``, ``finite_empirical_endpoint`` or the absence reason.

        ``finite_empirical_endpoint`` means the upper limit is the catalog's largest depth.
        """
        return self._statuses

    def copy_rows(self) -> np.ndarray:
        """Return ``(period, point, lower, upper, target p, effective count, p lower, p upper, hit fraction)`` rows.

        Returns
        -------
        numpy.ndarray
            ``(periods, 9)``; depths in the pair depth units, unavailable entries NaN.
        """
        return self._rows.copy()


class RainfallCatalogExposureResult:
    """The immutable catalog exposure at each return period, with the Beta interval inversion.

    Shares, hit fractions and independent exceedances describe independent storms. The exact event measure is
    kept so interval limits invert without interpolation; it holds one entry per distinct pair depth. Nothing
    here establishes interval coverage. Made by ``analyze`` or ``from_curve``.

    Parameters
    ----------
    measure : ExactRainfallMeasure
        The exact event measure over every storm-placement pair.
    rows : numpy.ndarray
        ``(periods, 10)`` exposure rows (``EXPOSURE_COLUMNS``).
    statuses : sequence of str
        The aligned availability states.
    storm_count, pair_count : int
        The catalog storm count N and the pair count.
    arrival_rate : float
        The catalog arrival rate in storms per year.
    source_identity : str
        The catalog and placement identity.
    fingerprint : str
        The source, input and method identity.
    """

    COLUMNS = 10
    """The column count of ``copy_rows``."""

    __slots__ = ("_measure", "_rows", "_statuses", "_storms", "_pairs", "_rate", "_source", "_fingerprint")

    def __init__(self, measure: ExactRainfallMeasure, rows: np.ndarray, statuses: Sequence[str], storm_count: int,
                 pair_count: int, arrival_rate: float, source_identity: str, fingerprint: str) -> None:
        self._measure = measure
        self._rows = rows
        self._statuses = tuple(statuses)
        self._storms = storm_count
        self._pairs = pair_count
        self._rate = arrival_rate
        self._source = source_identity
        self._fingerprint = fingerprint

    @property
    def count(self) -> int:
        """Return the number of return periods."""
        return len(self._statuses)

    @property
    def storm_count(self) -> int:
        """Return the catalog storm count N, in events."""
        return self._storms

    @property
    def pair_count(self) -> int:
        """Return the number of storm-placement pairs behind the measure."""
        return self._pairs

    @property
    def arrival_rate(self) -> float:
        """Return the catalog arrival rate lambda in storms per year, before any placement thinning."""
        return self._rate

    @property
    def maximum_depth(self) -> float:
        """Return the largest pair depth: the finite-catalog ceiling, not a meteorological bound."""
        return self._measure.maximum_depth

    @property
    def source_identity(self) -> str:
        """Return the catalog and placement identity the pairs came from."""
        return self._source

    @property
    def statuses(self) -> tuple[str, ...]:
        """Return ``available``, or ``beyond_catalog_support`` where no storm exceeds the reporting depth."""
        return self._statuses

    @property
    def result_fingerprint(self) -> str:
        """Return the source, input and method identity."""
        return self._fingerprint

    @property
    def measure(self) -> ExactRainfallMeasure:
        """Return the exact event measure."""
        return self._measure

    def copy_rows(self) -> np.ndarray:
        """Return the exposure rows, one per return period (``EXPOSURE_COLUMNS``).

        Returns
        -------
        numpy.ndarray
            ``(periods, 10)``: period, depth, S, lambda S, sum u, sum u**2, exceeding storms, hit fraction,
            independent exceedances and largest share; the last three NaN beyond catalog support.
        """
        return self._rows.copy()

    def _value(self, index: int, column: int) -> float:
        """Return one column of one exposure row."""
        if isinstance(index, bool) or not isinstance(index, Integral) or index < 0 or index >= self.count:
            raise out_of_range("index")
        return float(self._rows[int(index), column])

    def return_period(self, index: int) -> float:
        """Return the return period of one row, in years.

        Parameters
        ----------
        index : int
            Zero-based return-period index.

        Returns
        -------
        float
            The return period.
        """
        return self._value(index, 0)

    def depth(self, index: int) -> float:
        """Return the exact annual quantile at one return period, in the pair depth units.

        Parameters
        ----------
        index : int
            Zero-based return-period index.

        Returns
        -------
        float
            The reporting depth.
        """
        return self._value(index, 1)

    def hit_fraction(self, index: int) -> float:
        """Return the severity-weighted hit fraction ``sum u**2 / sum u`` at one reporting depth.

        Parameters
        ----------
        index : int
            Zero-based return-period index.

        Returns
        -------
        float
            The hit fraction in (0, 1], or NaN beyond catalog support.
        """
        return self._value(index, 7)

    def independent_exceedances(self, index: int) -> float:
        """Return the independent effective exceedances ``(sum u)**2 / sum u**2`` at one reporting depth.

        Parameters
        ----------
        index : int
            Zero-based return-period index.

        Returns
        -------
        float
            The count of independent exceedances, or NaN beyond catalog support.
        """
        return self._value(index, 8)

    def basin_hit_rate(self, index: int) -> float:
        """Return the basin-hit rate ``lambda p_hit(q)`` at one reporting depth, in events per year.

        Parameters
        ----------
        index : int
            Zero-based return-period index.

        Returns
        -------
        float
            The basin-hit rate, or NaN beyond catalog support.
        """
        return self._rate * self.hit_fraction(index)

    def beta_intervals(self, effective_event_count: float, confidence_level: float = 0.95,
                       hit_fraction: float = DOTNET_NAN) -> RainfallCatalogBetaIntervals:
        """Apply the reference event-scale Beta limits at each return period and invert them on the exact measure.

        Parameters
        ----------
        effective_event_count : float
            The effective event count ``N_eff`` in events, an explicit input this package never estimates; a
            nonpositive or nonfinite count leaves every interval unresolved.
        confidence_level : float, optional
            Two-sided pointwise confidence level in (0, 1); 0.95 by default.
        hit_fraction : float, optional
            One hit fraction in (0, 1] applied at every return period, or NaN (the default) for the
            severity-weighted hit fraction read at each reporting depth.

        Returns
        -------
        RainfallCatalogBetaIntervals
            The point depths, limits and Beta probabilities per return period, with explicit states.

        Raises
        ------
        ValueError
            For an invalid confidence level or supplied hit fraction.
        """
        level = float(confidence_level)
        if not math.isfinite(level) or level <= 0 or level >= 1:
            raise out_of_range("confidence_level")
        fraction_input = float(hit_fraction)
        supplied = not math.isnan(fraction_input)
        if supplied and not (0 < fraction_input <= 1):
            raise out_of_range("hit_fraction")
        if isinstance(effective_event_count, bool) or not isinstance(effective_event_count, Real):
            raise TypeError("effective_event_count must be a real number.")
        count = float(effective_event_count)
        rows = np.full((self.count, RainfallCatalogBetaIntervals.COLUMNS), DOTNET_NAN, dtype=np.float64)
        statuses = []
        alpha = (1 - level) / 2
        for i in range(self.count):
            period = self.return_period(i)
            fraction = fraction_input if supplied else self.hit_fraction(i)
            rows[i, 0] = period
            rows[i, 1] = self.depth(i)
            rows[i, 8] = fraction
            if math.isnan(fraction):
                statuses.append(self._statuses[i])
                continue
            # IEEE division: an underflowing basin-hit rate gives p = -inf (a zero-quantile boundary).
            p = 1 + _ieee_divide(log1p(-1 / period), self._rate * fraction)
            rows[i, 4] = p
            if p <= 0:
                statuses.append("zero_quantile_boundary")
                continue
            if not math.isfinite(count) or count <= 0:
                statuses.append("unresolved_equivalent_count")
                continue
            rows[i, 5] = count
            # 1 - p and, below, 1 - lower and 1 - upper cancel for rare rows (1 - upper is exactly 0 at p = 1 - 1e-3 for
            # N 30 to 45). Harmless here: the stored Beta quantiles are the rounded values, and the depths are read
            # from the event measure's step function, whose smallest positive survival is far above the lost digits.
            beta = Beta((count + 1) * p, (count + 1) * (1 - p))
            if not beta.parameters_valid:
                statuses.append("unresolved_beta_parameters")
                continue
            lower = float(beta.inverse_cdf(alpha))
            upper = float(beta.inverse_cdf(1 - alpha))
            if not math.isfinite(lower) or not math.isfinite(upper) or lower < 0 or upper > 1:
                statuses.append("unresolved_beta_quantiles")
                continue
            rows[i, 6] = lower
            rows[i, 7] = upper
            # The read is the same whether its argument is 0 or the lost 1e-45: both lie below the catalog's support.
            rows[i, 2] = self._measure.event_quantile(fraction * (1 - lower))
            rows[i, 3] = self._measure.event_quantile(fraction * (1 - upper))
            statuses.append("finite_empirical_endpoint" if rows[i, 3] == self._measure.maximum_depth else "available")
        return RainfallCatalogBetaIntervals(rows, statuses, count, level,
                                            "supplied_constant" if supplied else "severity_weighted_at_each_depth")


def _count_placements(storms: Sequence[int], storm_count: int) -> list[int]:
    """Count each storm's placements, refusing storms without one (``CountPlacements``)."""
    placements = [0] * storm_count
    for storm in storms:
        if storm < 0 or storm >= storm_count:
            raise out_of_range("storms")
        placements[storm] += 1
    if any(count == 0 for count in placements):
        raise argument_error("Every storm needs at least one valid placement.", "storms")
    return placements


def _compute(depths: list[float], masses: list[float], storms: list[int], placements: list[int], arrival_rate: float,
             return_periods: object, source_identity: str) -> RainfallCatalogExposureResult:
    """Build the exact event measure and read the exposure at each return period (``Compute``)."""
    require_not_none(return_periods, "return_periods")
    require_text(source_identity, "source_identity")
    rate = float(arrival_rate)
    if not math.isfinite(rate) or rate <= 0:
        raise out_of_range("arrival_rate")
    periods = np.atleast_1d(np.asarray(return_periods, dtype=np.float64)).ravel().tolist()
    if len(periods) < 1:
        raise argument_error("At least one return period is required.", "return_periods")
    for period in periods:
        if not math.isfinite(period) or period <= 1:
            raise argument_error("Annual return periods must be finite and greater than one year.", "return_periods")
    for depth in depths:
        if not math.isfinite(depth) or depth < 0:
            raise argument_error("Pair depths must be finite and nonnegative.", "pair_depths")
    # Sort copies only: the caller's pair order stays for the per-storm share counts.
    sorted_depths, weights = sort_with_items(np.array(depths, dtype=np.float64), np.array(masses, dtype=np.float64))
    measure = ExactRainfallMeasure(sorted_depths, weights, rate)
    storm_count = len(placements)
    rows = np.empty((len(periods), RainfallCatalogExposureResult.COLUMNS), dtype=np.float64)
    statuses = []
    for t, period in enumerate(periods):
        depth = measure.annual_quantile(1 / period)
        exceeding = [0] * storm_count
        for value, storm in zip(depths, storms, strict=True):
            if value > depth:
                exceeding[storm] += 1
        total = total_correction = squares = square_correction = largest = 0.0
        active = 0
        for i in range(storm_count):
            if exceeding[i] == 0:
                continue
            share = exceeding[i] / float(placements[i])
            total, total_correction = add_compensated(total, total_correction, share)
            squares, square_correction = add_compensated(squares, square_correction, share * share)
            largest = max(largest, share)
            active += 1
        survival = measure.survival(depth)
        # No storm exceeds the catalog's largest depth: the exposure there is undefined, not zero.
        rows[t] = (period, depth, survival, rate * survival, total, squares, active,
                   squares / total if active > 0 else DOTNET_NAN,
                   total * (total / squares) if active > 0 else DOTNET_NAN,
                   largest / total if active > 0 else DOTNET_NAN)
        statuses.append("available" if active > 0 else "beyond_catalog_support")

    def write(w: BinaryHash) -> None:
        w.string(METHOD_VERSION).string(source_identity).int32(storm_count).int32(len(depths)).double(rate)
        for value in rows.ravel().tolist():
            w.double(value)
        for status in statuses:
            w.string(status)
    return RainfallCatalogExposureResult(measure, rows, statuses, storm_count, len(depths), rate, source_identity,
                                         binary_hash(write))


def analyze(pair_depths: object, pair_storm_indices: object, storm_count: int, arrival_rate: float,
            return_periods: object, source_identity: str) -> RainfallCatalogExposureResult:
    """Measure the catalog exposure at each return period from storm-placement depths.

    The placements of one storm carry equal nominal probability ``1 / M_i``, so pair masses are
    ``1 / (N M_i)``. The reporting depth at return period ``T`` is the exact annual quantile
    ``inf{x : P(M > x) <= 1/T}``; shares use strict exceedance of it.

    Parameters
    ----------
    pair_depths : array_like
        Basin-average depth of each storm-placement pair; finite and nonnegative, in any order.
    pair_storm_indices : array_like
        Zero-based storm of each pair; every storm needs at least one pair.
    storm_count : int
        The catalog storm count N, each storm carrying equal weight.
    arrival_rate : float
        The catalog arrival rate lambda in storms per year, before any placement thinning.
    return_periods : array_like
        Annual return periods in years, each finite and greater than one, in caller order.
    source_identity : str
        Identity of the catalog and placement set the pairs came from.

    Returns
    -------
    RainfallCatalogExposureResult
        The exposure at each return period, with the exact event measure kept for interval inversion.

    Raises
    ------
    TypeError
        For missing arrays or identity.
    ValueError
        For misaligned or empty arrays, a storm without a pair, an invalid depth, period, storm count, storm
        index or arrival rate.
    """
    require_not_none(pair_depths, "pair_depths")
    require_not_none(pair_storm_indices, "pair_storm_indices")
    if isinstance(storm_count, bool) or not isinstance(storm_count, Integral):
        raise TypeError("storm_count must be an integer.")
    if storm_count < 1:
        raise out_of_range("storm_count")
    depths = np.asarray(pair_depths, dtype=np.float64).ravel().tolist()
    storms = [int(s) for s in np.asarray(pair_storm_indices).ravel().tolist()]
    if len(depths) < 1 or len(depths) != len(storms):
        raise argument_error("Pair depths and storm indices must be aligned and nonempty.", "pair_depths")
    placements = _count_placements(storms, int(storm_count))
    masses = [1.0 / storm_count / placements[s] for s in storms]
    return _compute(depths, masses, storms, placements, arrival_rate, return_periods, source_identity)


def from_curve(curve: ExactRainfallFrequencyCurve, return_periods: object) -> RainfallCatalogExposureResult:
    """Measure the catalog exposure from an exact rainfall curve, reusing its depths and nominal masses.

    Unequal storm exposure needs a separately derived weighting and is refused.

    Parameters
    ----------
    curve : ExactRainfallFrequencyCurve
        The exact curve over every valid placement of a catalog with uniform storm exposure.
    return_periods : array_like
        Annual return periods in years, each finite and greater than one, in caller order.

    Returns
    -------
    RainfallCatalogExposureResult
        The exposure at each return period; reporting depths equal the curve's annual quantiles.

    Raises
    ------
    TypeError
        For a missing curve or period list.
    ValueError
        For unequal storm exposure, a storm without a valid placement, or an invalid return period.
    """
    require_not_none(curve, "curve")
    table = curve.depth_table
    if not table.catalog.has_uniform_exposure:
        raise argument_error("Unequal storm exposure needs a separately derived exposure weighting.", "curve")
    if table.catalog.has_selection_weights:
        raise argument_error("Storm selection weights need a separately derived weighting: the Beta(1, n) limits "
                             "assume storms drawn with equal probability.", "curve")
    storms = table.storm_indices.tolist()
    placements = _count_placements(storms, len(table.catalog.storms))
    return _compute(table.depths.tolist(), table.nominal_probabilities.tolist(), storms, placements,
                    curve.arrival_rate, return_periods, curve.fingerprint)

